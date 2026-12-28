#include "simulating/environment.cuh"

// Simulating
#include "simulating/kernelSky.cuh"
#include "simulating/microPhysics.cuh"

// Rendering 
#include "rendering/cuda_render_gl.hpp"

// Math
#include "math/meteoformulas.cuh"
#include "math/cudaMath.cuh"

// Shared
#include "config.hpp"
#include "utils.cuh"
#include "geometry.hpp"

// Extras
#include <sstream>
#include <iostream>
#undef NDEBUG
#include <cassert>
#include <memory>
#include <unordered_map>

// Hip
#include "msvc_defines.h"
#include <hip/hip_runtime.h>

hipStream_t simStream;

environmentGPU::environmentGPU(const simParams& params) : m_params(params)
{
	// Initialize stream, give it the highest priority
	int leastPriority, greatestPriority;
	hipDeviceGetStreamPriorityRange(&leastPriority, &greatestPriority);
	hipStreamCreateWithPriority(&simStream, hipStreamNonBlocking, greatestPriority);
	hipError_t err = hipGetLastError();
	if (err != hipSuccess) {
		std::cerr << "error: environment.cu environmentGPU(): " << hipGetErrorString(err) << std::endl;
		assert(false);
	}
}

environmentGPU::~environmentGPU()
{
	freeData();
}

void environmentGPU::allocateData()
{
	if (allocatedData)
	{
		printf("CLOUDLIB MESSAGE: tried to allocate environment.cu data, but data was already allocated\n");
		return;
	}

	lockGlobal();
	hipDeviceSynchronize();

	// Set block and grid dimension based on GPU specs.
	getGridBlockDimsMultRes(const_cast<simParams&>(m_params));
	// Also some for when we want to include ghost cells.
	simParams tempNoGhostsLaunch;
	memcpy(&tempNoGhostsLaunch, &m_params, sizeof(simParams));
	getGridBlockDimsMultRes(tempNoGhostsLaunch, false);
	memcpy(m_launchDimGhost, tempNoGhostsLaunch.dataLaunch, MAXGRIDRESOLUTIONS * sizeof(launchDims));
	memcpy(m_launchDimGhostGround, tempNoGhostsLaunch.dataLaunchGround, MAXGRIDRESOLUTIONS * sizeof(launchDims));

	//getGridBlockDims(m_params.table, 0, m_gridDim, m_blockDim);

	hipDeviceProp_t prop;
	hipGetDeviceProperties(&prop, 0);
	unsigned int totalThreadsPerBlock = prop.maxThreadsPerBlock / 2; // Use smaller threads so we have more leeway
	unsigned int totalBlocksPerGrid = prop.maxBlocksPerMultiProcessor * prop.multiProcessorCount;
	unsigned int totalRegsPerThread = prop.regsPerBlock / totalThreadsPerBlock;

	// Fill info
	setConstantsKernelSky(0.0f, 0.0f, simStream);
	simKernelInfo.neighbourData = m_neighbourData;

	printf("[%sSim info%s] ", "\033[32m", "\033[0m");
	printf("Simulation Grid Info:\n");

	printf("[%sSim info%s] ", "\033[32m", "\033[0m");
	printf("Max Blocks: %i, Max Threads / 2: %i, Max Register Per Thread: %i\n", totalBlocksPerGrid, totalThreadsPerBlock, totalRegsPerThread);

	printf("[%sSim info%s] ", "\033[32m", "\033[0m");
	printf("GPU: %s\n", prop.name);

	printf("\n");

	for (int i = 0; i < m_params.table.grids; i++)
	{
		std::string name = "Main Grid: \n";
		if (i != 0) name = "Grid " + std::to_string(i) + "\n";

		printf("[%sSim info%s] ", "\033[32m", "\033[0m");
		printf(name.c_str());

		printf("[%sSim info%s] ", "\033[32m", "\033[0m");
		printf("Simulation size x: %i, y: %i, z: %i\n", m_params.table.grid[i].sizeX, m_params.table.grid[i].sizeY, m_params.table.grid[i].sizeZ);


		printf("[%sSim info%s] ", "\033[32m", "\033[0m");
		printf("Block Dimension x: %i y: %i\n", m_params.dataLaunch[i].blockDimX, m_params.dataLaunch[i].blockDimY);

		printf("[%sSim info%s] ", "\033[32m", "\033[0m");
		printf("Blocks on x axis: %i, Blocks on y axis: %i, Blocks on z axis: %i\n", m_params.dataLaunch[i].gridDimX, m_params.dataLaunch[i].gridDimY, m_params.dataLaunch[i].gridDimZ);

		printf("\n");
	}

	size_t freeMem, totalMem;
	hipMemGetInfo(&freeMem, &totalMem);

	// Prepare parameter GPU index, has to happen before calling any kernels
	for (int i = 0; i < m_params.table.grids; i++)
	{
		size_t skySize = m_params.table.grid[i].sizeX * m_params.table.grid[i].sizeY * m_params.table.grid[i].sizeZ;
		size_t groundSize = m_params.table.grid[i].sizeX * m_params.table.grid[i].sizeZ;
		hipMalloc((void**)&m_params.table.grid[i].indices, skySize * sizeof(int));
		hipMalloc((void**)&m_params.table.grid[i].indicesGround, groundSize * sizeof(int));
		hipMemsetAsync(m_params.table.grid[i].indices, 0, skySize, simStream);
		hipMemsetAsync(m_params.table.grid[i].indicesGround, 0, groundSize, simStream);
	}
	// Fill the indices
	multiGridKernelLauncher(setSimGridIndices, 0);

	// Debug
	//for (int i = 0; i < m_params.table.grids; i++)
	//{
	//	dim3 gridDim = dim3(m_params.dataLaunchGround[i].gridDimX, m_params.dataLaunchGround[i].gridDimY, m_params.dataLaunchGround[i].gridDimZ);
	//	dim3 blockDim = dim3(m_params.dataLaunchGround[i].blockDimX, m_params.dataLaunchGround[i].blockDimY, m_params.dataLaunchGround[i].blockDimZ);
	// INCORECCT SHOULD USE MANUAL PRINT
	//	debugPrintArrayI<<<gridDim, blockDim, 0, simStream>>>(m_params.table, i, m_params.table.grid[i].indicesGround, true);
	//}

	// Malloc space for the pointers
	// Current allocated space:
	//const int totalAllocatedSpace = ((26 * m_params.table.grid[0].size) + (11 * m_params.table.grid[0].sizeGround) + (7 * m_params.table.grid[0].sizeY) + 5) * sizeof(float);

	hipError_t err = hipGetLastError();
	if (err != hipSuccess)
	{
		std::cerr << "error environment.cu allocateData() : " << hipGetErrorString(err) << std::endl;
		assert(false);
	}


	// Environment Values
	hipMalloc((void**)&m_envGrid.Qv, m_params.table.totalSize * sizeof(float));
	hipMalloc((void**)&m_envGrid.Qw, m_params.table.totalSize * sizeof(float));
	hipMalloc((void**)&m_envGrid.Qc, m_params.table.totalSize * sizeof(float));
	hipMalloc((void**)&m_envGrid.Qr, m_params.table.totalSize * sizeof(float));
	hipMalloc((void**)&m_envGrid.Qs, m_params.table.totalSize * sizeof(float));
	hipMalloc((void**)&m_envGrid.Qi, m_params.table.totalSize * sizeof(float));
	hipMalloc((void**)&m_envGrid.potTemp, m_params.table.totalSize * sizeof(float));
	hipMalloc((void**)&m_envGrid.velfieldX, m_params.table.totalSize * sizeof(float));
	hipMalloc((void**)&m_envGrid.velfieldY, m_params.table.totalSize * sizeof(float));
	hipMalloc((void**)&m_envGrid.velfieldZ, m_params.table.totalSize * sizeof(float));
	hipMalloc((void**)&m_envGrid.pressure, m_params.table.totalSize * sizeof(float));

	// Middle-Man Buffer 
	hipMalloc((void**)&m_middleManBuffer.Qv, m_params.table.totalSize * sizeof(float));
	hipMalloc((void**)&m_middleManBuffer.Qw, m_params.table.totalSize * sizeof(float));
	hipMalloc((void**)&m_middleManBuffer.Qc, m_params.table.totalSize * sizeof(float));
	hipMalloc((void**)&m_middleManBuffer.Qr, m_params.table.totalSize * sizeof(float));
	hipMalloc((void**)&m_middleManBuffer.Qs, m_params.table.totalSize * sizeof(float));
	hipMalloc((void**)&m_middleManBuffer.Qi, m_params.table.totalSize * sizeof(float));
	hipMalloc((void**)&m_middleManBuffer.potTemp, m_params.table.totalSize * sizeof(float));
	hipMalloc((void**)&m_middleManBuffer.velfieldX, m_params.table.totalSize * sizeof(float));
	hipMalloc((void**)&m_middleManBuffer.velfieldY, m_params.table.totalSize * sizeof(float));
	hipMalloc((void**)&m_middleManBuffer.velfieldZ, m_params.table.totalSize * sizeof(float));
	hipMalloc((void**)&m_middleManBuffer.pressure, m_params.table.totalSize * sizeof(float));


	// Ground values
	hipMalloc((void**)&m_groundGrid.Qrs, m_params.table.totalGroundSize * sizeof(float));
	hipMalloc((void**)&m_groundGrid.Qgr, m_params.table.totalGroundSize * sizeof(float));
	hipMalloc((void**)&m_groundGrid.Qgs, m_params.table.totalGroundSize * sizeof(float));
	hipMalloc((void**)&m_groundGrid.Qgi, m_params.table.totalGroundSize * sizeof(float));
	hipMalloc((void**)&m_groundGrid.P, m_params.table.totalGroundSize * sizeof(float));
	hipMalloc((void**)&m_groundGrid.t, m_params.table.totalGroundSize * sizeof(float));
	hipMalloc((void**)&m_groundGrid.T, m_params.table.totalGroundSize * sizeof(float));
	hipMalloc((void**)&m_dummyArrayGround, m_params.table.totalGroundSize * sizeof(float));
	hipMalloc((void**)&m_dummyArrayGround2, m_params.table.totalGroundSize * sizeof(float));

	hipMalloc((void**)&m_GHeight, m_params.table.totalGroundSize * sizeof(int));
	hipMalloc((void**)&m_dummyGHeight, m_params.table.totalGroundSize * sizeof(int));

	hipMalloc((void**)&m_array, m_params.table.totalSize * sizeof(float));
	hipMalloc((void**)&m_outputArray, m_params.table.totalSize * sizeof(float));
	hipMalloc((void**)&m_storPres, m_params.table.totalSize * sizeof(float));
	hipMalloc((void**)&m_neighbourData, m_params.table.totalSize * sizeof(Neigh));
	hipMalloc((void**)&m_density, m_params.table.totalSize * sizeof(float));
	hipMalloc((void**)&m_densityAir, m_params.table.totalSize * sizeof(float));
	hipMalloc((void**)&m_oldDensityAir, m_params.table.totalSize * sizeof(float));

	hipMalloc((void**)&m_microPhysRes, sizeof(microPhysicsParams));

	//Default values
	hipMalloc((void**)&m_defaultPressure, m_params.table.totalYSize * sizeof(float));
	hipMalloc((void**)&m_defaultVelX, m_params.table.totalYSize * sizeof(float));
	hipMalloc((void**)&m_defaultVelZ, m_params.table.totalYSize * sizeof(float));
	hipMalloc((void**)&m_isentropicTemp, m_params.table.totalYSize * sizeof(float));
	hipMalloc((void**)&m_isentropicVapor, m_params.table.totalYSize * sizeof(float));
	hipMalloc((void**)&m_dummyArrayY, m_params.table.totalYSize * sizeof(float));
	hipMalloc((void**)&m_dummyArrayY2, m_params.table.totalYSize * sizeof(float));

	//Heat
	hipMalloc((void**)&m_condens, m_params.table.totalSize * sizeof(float));
	hipMalloc((void**)&m_depos, m_params.table.totalSize * sizeof(float));
	hipMalloc((void**)&m_freeze, m_params.table.totalSize * sizeof(float));

	//Single values
	hipMalloc((void**)&m_singleStor0, sizeof(float));
	hipMalloc((void**)&m_dtStor, sizeof(float));
	hipMalloc((void**)&m_singleStor1, sizeof(int));
	hipMalloc((void**)&m_sigma0, sizeof(float));
	hipMalloc((void**)&m_sigma1, sizeof(float));
	hipMalloc((void**)&m_firstValid, sizeof(int));
	hipMalloc((void**)&m_storBool, sizeof(bool));

	hipStreamSynchronize(simStream);
	err = hipGetLastError();
	if (err != hipSuccess) {
		std::cerr << "error environment.cu allocateData() 2: " << hipGetErrorString(err) << std::endl;
		assert(false);
	}

	//Extra storage
	hipMalloc((void**)&m_stor0, m_params.table.totalSize * sizeof(float));
	hipMalloc((void**)&m_stor1, m_params.table.totalSize * sizeof(float));
	hipMalloc((void**)&m_stor2, m_params.table.totalSize * sizeof(float));
	hipMalloc((void**)&m_storGrid3, MAXGRIDRESOLUTIONS * sizeof(float));
	hipMalloc((void**)&m_subDtGrids, MAXGRIDRESOLUTIONS * sizeof(float));
	hipMalloc((void**)&m_A, m_params.table.totalSize * sizeof(float4));
	hipMalloc((void**)&m_precon, m_params.table.totalSize * sizeof(float));

	// Debug Values
	hipMalloc((void**)&m_debugArray0, m_params.table.totalSize * sizeof(float));
	hipMalloc((void**)&m_debugArray1, m_params.table.totalSize * sizeof(float));
	hipMalloc((void**)&m_debugArray2, m_params.table.totalSize * sizeof(float));

	hipMemsetAsync(m_envGrid.Qv, 0, m_params.table.totalSize * sizeof(float), simStream);
	hipMemsetAsync(m_envGrid.Qw, 0, m_params.table.totalSize * sizeof(float), simStream);
	hipMemsetAsync(m_envGrid.Qc, 0, m_params.table.totalSize * sizeof(float), simStream);
	hipMemsetAsync(m_envGrid.Qr, 0, m_params.table.totalSize * sizeof(float), simStream);
	hipMemsetAsync(m_envGrid.Qs, 0, m_params.table.totalSize * sizeof(float), simStream);
	hipMemsetAsync(m_envGrid.Qi, 0, m_params.table.totalSize * sizeof(float), simStream);
	hipMemsetAsync(m_envGrid.potTemp, 0, m_params.table.totalSize * sizeof(float), simStream);
	hipMemsetAsync(m_envGrid.velfieldX, 0, m_params.table.totalSize * sizeof(float), simStream);
	hipMemsetAsync(m_envGrid.velfieldY, 0, m_params.table.totalSize * sizeof(float), simStream);
	hipMemsetAsync(m_envGrid.velfieldZ, 0, m_params.table.totalSize * sizeof(float), simStream);

	// Middle-man buffer
	hipMemsetAsync(m_middleManBuffer.Qv, 0, m_params.table.totalSize * sizeof(float), simStream);
	hipMemsetAsync(m_middleManBuffer.Qw, 0, m_params.table.totalSize * sizeof(float), simStream);
	hipMemsetAsync(m_middleManBuffer.Qc, 0, m_params.table.totalSize * sizeof(float), simStream);
	hipMemsetAsync(m_middleManBuffer.Qr, 0, m_params.table.totalSize * sizeof(float), simStream);
	hipMemsetAsync(m_middleManBuffer.Qs, 0, m_params.table.totalSize * sizeof(float), simStream);
	hipMemsetAsync(m_middleManBuffer.Qi, 0, m_params.table.totalSize * sizeof(float), simStream);
	hipMemsetAsync(m_middleManBuffer.potTemp, 0, m_params.table.totalSize * sizeof(float), simStream);
	hipMemsetAsync(m_middleManBuffer.velfieldX, 0, m_params.table.totalSize * sizeof(float), simStream);
	hipMemsetAsync(m_middleManBuffer.velfieldY, 0, m_params.table.totalSize * sizeof(float), simStream);
	hipMemsetAsync(m_middleManBuffer.velfieldZ, 0, m_params.table.totalSize * sizeof(float), simStream);


	multiGridKernelLauncherGround(setToValue, 0, m_groundGrid.Qrs, 0.001f, true, false);
	hipMemsetAsync(m_groundGrid.Qgr, 0, m_params.table.totalGroundSize * sizeof(float), simStream);
	hipMemsetAsync(m_groundGrid.Qgs, 0, m_params.table.totalGroundSize * sizeof(float), simStream);
	hipMemsetAsync(m_groundGrid.Qgi, 0, m_params.table.totalGroundSize * sizeof(float), simStream);
	multiGridKernelLauncherGround(setToValue, 0, m_groundGrid.P, 1000.0f, true, false);
	multiGridKernelLauncherGround(setToValue, 0, m_groundGrid.T, 315.15f, true, false);
	hipMemsetAsync(m_groundGrid.t, 0, m_params.table.totalGroundSize * sizeof(float), simStream);

	hipStreamSynchronize(simStream);
	err = hipGetLastError();
	if (err != hipSuccess) {
		std::cerr << "error environment.cu allocateData() 3: " << hipGetErrorString(err) << std::endl;
		assert(false);
	}

	// Init graphs
	initDiffuseGPUGraph(m_envGrid.potTemp, 0);
	initDiffuseGPUGraph(m_envGrid.Qv, 1);
	initDiffuseGPUGraph(m_envGrid.velfieldX, 2);
	initDiffuseGPUGraph(m_envGrid.velfieldY, 3);
	initDiffuseGPUGraph(m_envGrid.velfieldZ, 4);
	initDiffuseGPUGraph(m_envGrid.Qw, 5);
	initDiffuseGPUGraph(m_envGrid.Qc, 5);
	initDiffuseGPUGraph(m_envGrid.Qr, 5);
	initDiffuseGPUGraph(m_envGrid.Qs, 5);
	initDiffuseGPUGraph(m_envGrid.Qi, 5);
	
	hipStreamSynchronize(simStream);
	err = hipGetLastError();
	if (err != hipSuccess) {
		std::cerr << "error envirnoment.cu allocateData() 4: " << hipGetErrorString(err) << std::endl;
		assert(false);
	}

	for (int i = 0; i < m_params.table.grids; i++)
	{
		initAdvectPPMWGPUGraph(i, m_envGrid.potTemp, m_isentropicTemp, BOUNDSTEMP, NONE);
		initAdvectPPMWGPUGraph(i, m_envGrid.velfieldX, m_defaultVelX, BOUNDSVELXZ, RIGHT);
		initAdvectPPMWGPUGraph(i, m_envGrid.velfieldY, m_dummyArrayY, BOUNDSVELY, UP);
		initAdvectPPMWGPUGraph(i, m_envGrid.velfieldZ, m_defaultVelZ, BOUNDSVELXZ, FORWARD);
		initAdvectPPMWGPUGraph(i, m_envGrid.Qv, m_isentropicVapor, BOUNDSVAPOR, NONE);
		initAdvectPPMWGPUGraph(i, m_envGrid.Qw, m_dummyArrayY, BOUNDSMIXINGRATIOS, NONE);
		initAdvectPPMWGPUGraph(i, m_envGrid.Qc, m_dummyArrayY, BOUNDSMIXINGRATIOS, NONE);
		initAdvectPPMWGPUGraph(i, m_envGrid.Qr, m_dummyArrayY, BOUNDSMIXINGRATIOS, NONE);
		initAdvectPPMWGPUGraph(i, m_envGrid.Qs, m_dummyArrayY, BOUNDSMIXINGRATIOS, NONE);
		initAdvectPPMWGPUGraph(i, m_envGrid.Qi, m_dummyArrayY, BOUNDSMIXINGRATIOS, NONE);
	}

	initPressureProjectGraph();

	// Check how much memory we used
	size_t freeMem2;
	hipMemGetInfo(&freeMem2, &totalMem);
	size_t memUsed = (freeMem / 1024 / 1024) - (freeMem2 / 1024 / 1024);

	printf("GPU Memory allocated: %zu\n", memUsed);

	// Last error check to make sure initialization went correct
	hipDeviceSynchronize();
	err = hipGetLastError();
	if (err != hipSuccess) {
		std::cerr << "error envirnoment.cu allocateData() 4: " << hipGetErrorString(err) << std::endl;
		assert(false);
	}

	allocatedData = true;

	unlockGlobal();
}

void environmentGPU::freeData()
{
	if (!allocatedData) return;

	// Make sure the stream is up-to-date
	hipStreamSynchronize(simStream); // TODO: what if kernel is in the middle of its run and we free data? Check if issue, maybe use events.

	lockGlobal();

	//Free space
	hipFree(m_debugArray2);
	hipFree(m_debugArray1);
	hipFree(m_debugArray0);

	hipFree(m_precon);
	hipFree(m_A);
	hipFree(m_subDtGrids);
	hipFree(m_storGrid3);
	hipFree(m_stor2);
	hipFree(m_stor1);
	hipFree(m_stor0);

	hipFree(m_storBool);
	hipFree(m_firstValid);
	hipFree(m_sigma1);
	hipFree(m_sigma0);
	hipFree(m_dtStor);
	hipFree(m_singleStor1);
	hipFree(m_singleStor0);

	hipFree(m_freeze);
	hipFree(m_depos);
	hipFree(m_condens);

	hipFree(m_dummyArrayY2);
	hipFree(m_dummyArrayY);
	hipFree(m_isentropicVapor);
	hipFree(m_isentropicTemp);
	hipFree(m_defaultVelZ);
	hipFree(m_defaultVelX);
	hipFree(m_defaultPressure);

	hipFree(m_oldDensityAir);
	hipFree(m_densityAir);
	hipFree(m_microPhysRes);
	hipFree(m_density);
	hipFree(m_neighbourData);
	hipFree(m_storPres);
	hipFree(m_outputArray);
	hipFree(m_array);

	hipFree(m_dummyGHeight);
	hipFree(m_GHeight);

	hipFree(m_dummyArrayGround2);
	hipFree(m_dummyArrayGround);
	hipFree(m_groundGrid.T);
	hipFree(m_groundGrid.t);
	hipFree(m_groundGrid.P);
	hipFree(m_groundGrid.Qgi);
	hipFree(m_groundGrid.Qgs);
	hipFree(m_groundGrid.Qgr);
	hipFree(m_groundGrid.Qrs);

	// Middle-man buffer
	hipFree(m_middleManBuffer.pressure);
	hipFree(m_middleManBuffer.velfieldZ);
	hipFree(m_middleManBuffer.velfieldY);
	hipFree(m_middleManBuffer.velfieldX);
	hipFree(m_middleManBuffer.potTemp);
	hipFree(m_middleManBuffer.Qi);
	hipFree(m_middleManBuffer.Qs);
	hipFree(m_middleManBuffer.Qr);
	hipFree(m_middleManBuffer.Qc);
	hipFree(m_middleManBuffer.Qw);
	hipFree(m_middleManBuffer.Qv);

	hipFree(m_envGrid.pressure);
	hipFree(m_envGrid.velfieldZ);
	hipFree(m_envGrid.velfieldY);
	hipFree(m_envGrid.velfieldX);
	hipFree(m_envGrid.potTemp);
	hipFree(m_envGrid.Qi);
	hipFree(m_envGrid.Qs);
	hipFree(m_envGrid.Qr);
	hipFree(m_envGrid.Qc);
	hipFree(m_envGrid.Qw);
	hipFree(m_envGrid.Qv);

	// Destroy and clear graphs
	for (auto graph : m_diffuseExecutionGraphs)
	{
		hipGraphExecDestroy(reinterpret_cast<hipGraphExec_t>(graph.second));
	}
	for (auto graph : m_advectExecutionGraphs)
	{
		hipGraphExecDestroy(reinterpret_cast<hipGraphExec_t>(graph.second));
	}
	hipGraphExecDestroy(reinterpret_cast<hipGraphExec_t>(m_pressureprojectExecutionGraph));
	m_diffuseExecutionGraphs.clear();
	m_advectExecutionGraphs.clear();
	m_pressureprojectExecutionGraph = nullptr;


	// Check if everything went right
	hipStreamSynchronize(simStream);
	hipError_t err = hipGetLastError();
	if (err != hipSuccess) {
		std::cerr << "error environment.cu freeData: " << hipGetErrorString(err) << std::endl;
		assert(false);
	}

	allocatedData = false;

	unlockGlobal();
}

void environmentGPU::init(int level, float* potTemps, glm::vec3* velField, float* Qv, float* groundTemp, float* groundPres, float* pressures, float* smallPressure)
{
	// Allocate data first if we have not done it yet.
	if (!allocatedData) allocateData();

	// Synchronize all GPU
	hipDeviceSynchronize();
	const gridData& grid = m_params.table.grid[level];

	dim3 gridDimGround = dim3(m_params.dataLaunchGround[level].gridDimX, m_params.dataLaunchGround[level].gridDimY, m_params.dataLaunchGround[level].gridDimZ);
	dim3 blockDimGround = dim3(m_params.dataLaunchGround[level].blockDimX, m_params.dataLaunchGround[level].blockDimY, m_params.dataLaunchGround[level].blockDimZ);
	dim3 gridDim = dim3(m_params.dataLaunch[level].gridDimX, m_params.dataLaunch[level].gridDimY, m_params.dataLaunch[level].gridDimZ);
	dim3 blockDim = dim3(m_params.dataLaunch[level].blockDimX, m_params.dataLaunch[level].blockDimY, m_params.dataLaunch[level].blockDimZ);
	dim3 gridDimGhost = dim3(m_launchDimGhost[level].gridDimX, m_launchDimGhost[level].gridDimY, m_launchDimGhost[level].gridDimZ);
	dim3 blockDimGhost = dim3(m_launchDimGhost[level].blockDimX, m_launchDimGhost[level].blockDimY, m_launchDimGhost[level].blockDimZ);
	dim3 gridDimGhostGround = dim3(m_launchDimGhostGround[level].gridDimX, m_launchDimGhostGround[level].gridDimY, m_launchDimGhostGround[level].gridDimZ);
	dim3 blockDimGhostGround = dim3(m_launchDimGhostGround[level].blockDimX, m_launchDimGhostGround[level].blockDimY, m_launchDimGhostGround[level].blockDimZ);

	//Init sky
	hipMemcpyAsync(&m_envGrid.potTemp[grid.idxOffset], potTemps, grid.size * sizeof(float), hipMemcpyHostToDevice, simStream);
	
	// Init events
	hipEventCreate(reinterpret_cast<hipEvent_t*>(&m_renderCopyReadyEvent));
	hipEventCreate(reinterpret_cast<hipEvent_t*>(&m_simCopyReadyEvent));
	hipEventCreate(reinterpret_cast<hipEvent_t*>(&m_maxVelEvent));

	//First check
	hipDeviceSynchronize();
	hipError_t err = hipGetLastError();
	if (err != hipSuccess) {
		std::cerr << "error environment.cu init() : " << hipGetErrorString(err) << std::endl;
		assert(false);
	}


	{
		float* velX = new float[grid.size];
		float* velY = new float[grid.size];
		float* velZ = new float[grid.size];

		for (int i = 0; i < grid.size; i++)
		{
			velX[i] = velField[i].x;
			velY[i] = velField[i].y;
			velZ[i] = velField[i].z;
		}
		// Add index offset for this current grid
		hipMemcpyAsync(&m_envGrid.velfieldX[grid.idxOffset], velX, grid.size * sizeof(float), hipMemcpyHostToDevice, simStream);
		hipMemcpyAsync(&m_envGrid.velfieldY[grid.idxOffset], velY, grid.size * sizeof(float), hipMemcpyHostToDevice, simStream);
		hipMemcpyAsync(&m_envGrid.velfieldZ[grid.idxOffset], velZ, grid.size * sizeof(float), hipMemcpyHostToDevice, simStream);

		delete[] velX;
		delete[] velY;
		delete[] velZ;
	}

	hipMemcpyAsync(&m_envGrid.Qv[grid.idxOffset], Qv, grid.size * sizeof(float), hipMemcpyHostToDevice, simStream);

	hipMemcpyAsync(&m_groundGrid.T[grid.idxOffsetGround], groundTemp, grid.sizeGround * sizeof(float), hipMemcpyHostToDevice, simStream);

	hipMemcpyAsync(&m_groundGrid.P[grid.idxOffsetGround], groundPres, grid.sizeGround * sizeof(float), hipMemcpyHostToDevice, simStream);
	hipMemcpyAsync(&m_defaultPressure[grid.idxOffsetY], smallPressure, grid.sizeY * sizeof(float), hipMemcpyHostToDevice, simStream);
	hipMemcpyAsync(&m_envGrid.pressure[grid.idxOffset], pressures, grid.size * sizeof(float), hipMemcpyHostToDevice, simStream);

	// Set values using offset, with the 2D, you can add an offset
	// This also works for 3D, since we first store the X then Y then Z, so we can just ignore the Z.
	// This does work with possible children since it will only do it for the first slice which never includes children.
	int offsetFreeSlice = level == 0 ? 0 : grid.resDecrease + grid.resDecrease * grid.sizeX * grid.sizeY + grid.idxOffset; // Offset for ghost cells
	hipMemcpy2DAsync(&m_isentropicTemp[grid.idxOffsetY], sizeof(float), &m_envGrid.potTemp[offsetFreeSlice], grid.sizeX * sizeof(float), sizeof(float), grid.sizeY, hipMemcpyDeviceToDevice, simStream);
	//hipMemcpy2DAsync(&potTemps[grid.idxOffsetY], sizeof(float), &m_envGrid.potTemp[offsetFreeSlice], grid.sizeX * sizeof(float), sizeof(float), grid.sizeY, cudaMemcpyDeviceToHost, simStream);
	
	hipMemcpy2DAsync(&m_isentropicVapor[grid.idxOffsetY], sizeof(float), &m_envGrid.Qv[offsetFreeSlice], grid.sizeX * sizeof(float), sizeof(float), grid.sizeY, hipMemcpyDeviceToDevice, simStream);
	hipMemcpy2DAsync(&m_defaultVelX[grid.idxOffsetY], sizeof(float), &m_envGrid.velfieldX[offsetFreeSlice], grid.sizeX * sizeof(float), sizeof(float), grid.sizeY, hipMemcpyDeviceToDevice, simStream);
	hipMemcpy2DAsync(&m_defaultVelZ[grid.idxOffsetY], sizeof(float), &m_envGrid.velfieldZ[offsetFreeSlice], grid.sizeX * sizeof(float), sizeof(float), grid.sizeY, hipMemcpyDeviceToDevice, simStream);

	multiGridKernelLauncherY(debugPrintArray, 0, m_isentropicTemp, false, true);

	multiGridKernelLauncherY(setToValue, 0, m_dummyArrayY, 1.0f, false, true);
	// Randomize the environment a bit
	randomArray<<<gridDim, blockDim, 0, simStream>>>(m_params.table, level, m_envGrid.potTemp, -0.1f, 0.1f, 100, false);
	randomArray<<<gridDim, blockDim, 0, simStream>>>(m_params.table, level, m_envGrid.Qv, 0.0f, 0.0001f, 101, false);
	randomArray<<<gridDim, blockDim, 0, simStream>>>(m_params.table, level, m_envGrid.velfieldX, -0.2f, 0.2f, 102, false);
	randomArray<<<gridDim, blockDim, 0, simStream>>>(m_params.table, level, m_envGrid.velfieldY, -0.2f, 0.2f, 103, false);
	randomArray<<<gridDim, blockDim, 0, simStream>>>(m_params.table, level, m_envGrid.velfieldZ, -0.2f, 0.2f, 104, false);

	hipDeviceSynchronize();
	err = hipGetLastError();
	if (err != hipSuccess) {
		std::cerr << "error environment.cu init() 2: " << hipGetErrorString(err) << std::endl;
		assert(false);
	}

	// Reset pressure
	hipMemsetAsync(&m_storPres[grid.idxOffset], 0, grid.size * sizeof(float), simStream);

	//Init ground
	float* noise = new float[grid.sizeX * grid.sizeZ];
	float* noiseGPU = nullptr;
	hipMallocAsync(reinterpret_cast<void**>(&noiseGPU), grid.sizeX * grid.sizeZ * sizeof(float), simStream);
	//Generate noise
	PNoise2D(100, noise, grid.sizeX, grid.sizeZ, 12);
	hipDeviceSynchronize(); // Sync GPU and CPU before copy
	err = hipGetLastError();
	if (err != hipSuccess) {
		std::cerr << "error environment.cu init() 3: " << hipGetErrorString(err) << std::endl;
		assert(false);
	}
	hipMemcpyAsync(noiseGPU, noise, grid.sizeX * grid.sizeZ * sizeof(float), hipMemcpyHostToDevice, simStream);
	const float maxHeight = 0.2f;
	initGroundHeightGPU<<<gridDimGhostGround, blockDimGhostGround, 0, simStream >>>(grid, m_GHeight, noiseGPU, maxHeight);

	hipStreamSynchronize(simStream);
	err = hipGetLastError();
	if (err != hipSuccess) {
		std::cerr << "error environment.cu init() 4: " << hipGetErrorString(err) << std::endl;
		assert(false);
	}

	hipFree(noiseGPU);
	free(noise);

	if (level == m_params.table.grids - 1) // At final grid initialization
	{
		// Set sub steps for current initialization. 
		updateSubSteps(1.0f / 60.0f, 1.0f);
	}

	err = hipGetLastError();
	if (err != hipSuccess) {
		std::cerr << "error environment.cu init() 4: " << hipGetErrorString(err) << std::endl;
		assert(false);
	}

	//Initialize density
	hipMemsetAsync(&m_densityAir[grid.idxOffset], 0, grid.size * sizeof(float), simStream);
	initDensity <<<gridDim, blockDim, 0, simStream >>> (m_params.table, level, m_GHeight, m_densityAir, m_envGrid.potTemp, m_envGrid.pressure, m_envGrid.Qv, m_groundGrid.P);
	hipMemcpyAsync(&m_oldDensityAir[grid.idxOffset], &m_densityAir[grid.idxOffset], grid.size * sizeof(float), hipMemcpyDeviceToDevice, simStream);

	//Reset values that are in ground
	hipStreamSynchronize(simStream);

	resetValueInGround <<<gridDim, blockDim, 0, simStream >>> (m_params.table, level, m_envGrid.potTemp, m_GHeight);
	resetValueInGround <<<gridDim, blockDim, 0, simStream >>> (m_params.table, level, m_envGrid.Qv, m_GHeight);
	resetValueInGround <<<gridDim, blockDim, 0, simStream >>> (m_params.table, level, m_envGrid.Qw, m_GHeight);
	resetValueInGround <<<gridDim, blockDim, 0, simStream >>> (m_params.table, level, m_envGrid.Qc, m_GHeight);
	resetValueInGround <<<gridDim, blockDim, 0, simStream >>> (m_params.table, level, m_envGrid.Qr, m_GHeight);
	resetValueInGround <<<gridDim, blockDim, 0, simStream >>> (m_params.table, level, m_envGrid.Qs, m_GHeight);
	resetValueInGround <<<gridDim, blockDim, 0, simStream >>> (m_params.table, level, m_envGrid.Qi, m_GHeight);
	resetValueInGround <<<gridDim, blockDim, 0, simStream >>> (m_params.table, level, m_envGrid.velfieldX, m_GHeight);
	resetValueInGround <<<gridDim, blockDim, 0, simStream >>> (m_params.table, level, m_envGrid.velfieldY, m_GHeight);
	resetValueInGround <<<gridDim, blockDim, 0, simStream >>> (m_params.table, level, m_envGrid.velfieldZ, m_GHeight);
	hipStreamSynchronize(simStream);
	err = hipGetLastError();
	if (err != hipSuccess) {
		std::cerr << "error environment.cu init() 5: " << hipGetErrorString(err) << std::endl;
		assert(false);
	}

	// Neighbor init
	hipMemsetAsync(&m_neighbourData[grid.idxOffset], 0, grid.size * sizeof(Neigh), simStream);
	computeNeighbourGPU <<<gridDim, blockDim, 0, simStream >>> (m_params.table, level, m_GHeight, m_neighbourData);
	// Ground temp init
	computeIsenTempGroundGPU <<<gridDimGround, blockDimGround, 0, simStream >>> (m_params.table, level, m_groundGrid.T, m_isentropicTemp, m_groundGrid.P, m_envGrid.pressure, m_GHeight);
	
	hipStreamSynchronize(simStream);
	err = hipGetLastError();
	if (err != hipSuccess) {
		std::cerr << "error environment.cu init() 6: " << hipGetErrorString(err) << std::endl;
		assert(false);
	}

	// Start with readying the simulation
	hipEventRecord(reinterpret_cast<hipEvent_t>(m_simCopyReadyEvent), simStream);


	//Init other classes
	initKernelSky(simStream);
	initGammasMicroPhysics(simStream);
	
	// Some more memory initializations
	hipMemsetAsync(&m_dummyGHeight[grid.idxOffsetGround], 0, grid.sizeGround * sizeof(float), simStream);
	hipMemsetAsync(&m_outputArray[grid.idxOffset], 0, grid.size * sizeof(float), simStream);

	hipStreamSynchronize(simStream);
	err = hipGetLastError();
	if (err != hipSuccess) {
		std::cerr << "error environment.cu init() 7: " << hipGetErrorString(err) << std::endl;
		assert(false);
	}
}

void environmentGPU::resize()
{
	freeData();
	allocateData();
}

void environmentGPU::updateGPU(const float dt, const float speed)
{
	//Main function that goes through the loop
	hipError_t err = hipGetLastError();

	m_updatingSimulation = true;

	// Set values info
	setConstantsKernelSky(dt, speed, simStream);
	float dtSpeed = dt * speed;
	hipMemcpyAsync(m_dtStor, &dtSpeed, sizeof(float), hipMemcpyHostToDevice, simStream);  // Copy over dt value
	multiGridKernelLauncher(setToValue, 0, m_density, 1.0f, false, false);

	// Update ground if changed
	if (m_updateGround) updateOutOfSyncGround();

	err = hipGetLastError();
	if (err != hipSuccess) {
		std::cerr << "error environment.cu updateGPU(): " << hipGetErrorString(err) << std::endl;
		assert(false);
	}

	// 1. Update total incoming solar radiation 
	// 2. Update Ground
	// 3. Update Sky
	// 4. Update Grid

	// 1.
	const float irridiance = irridianceGPU();
	hipStreamSynchronize(simStream);
	err = hipGetLastError();
	if (err != hipSuccess) {
		std::cerr << "error environment.cu updateGPU() 2: " << hipGetErrorString(err) << std::endl;
		assert(false);
	}


	// 2. ---------GROUND----------
	{
		// 1. Advect microphysics ground
		// 2. Compute Cloud Covering Fraction 
		// 3. Update ground temperature
		// 4. Update microphysic process ground and updateInput ground temp, also precip hitting ground

		// 1.
		advectGroundWater();

		// 2.
		groundCoverageFactor();

		// 3.
		updateGroundTemps(irridiance);

		// 4.
		microPhysicsGroundGPU(dt, speed, irridiance);
		hipDeviceSynchronize();
		err = hipGetLastError();
		if (err != hipSuccess) {
			std::cerr << "error environment.cu updateGPU() another: " << hipGetErrorString(err) << std::endl;
			assert(false);
		}
	}

	// DEbug test
	diffuseGPU(m_envGrid.potTemp, 0);
	diffuseGPU(m_envGrid.Qv, 1);
	hipDeviceSynchronize();
	err = hipGetLastError();
	if (err != hipSuccess) {
		std::cerr << "error environment.cu updateGPU() another: " << hipGetErrorString(err) << std::endl;
		assert(false);
	}
	//advectPPMWGPU(m_envGrid.potTemp, m_isentropicTemp, BOUNDSTEMP, NONE);

	// 3. -----------SKY-----------
	{
		// 1. Diffuse and Advect Potential Temp
		
		// 2. Add Forces, Diffuse, Advect and Pressure Project Velocity Field
		
		// 3. Diffuse and Advect water content of Qj
		
		// 4. Update microphysics and Compute heat transfer 

		//// 1. 
		//setTempsAtGround();
		//diffuseGPU(m_envGrid.potTemp, 0);
		//advectPPMWGPU(m_envGrid.potTemp, m_isentropicTemp, BOUNDSTEMP, NONE);
		//err = hipGetLastError();
		//if (err != hipSuccess) {
		//	std::cerr << "error environment.cu updateGPU() 4: " << hipGetErrorString(err) << std::endl;
		//	assert(false);
		//}

		////2.
		//calculateBuoyancy();

		//diffuseGPU(m_envGrid.velfieldX, 2);
		//diffuseGPU(m_envGrid.velfieldY, 3);
		//diffuseGPU(m_envGrid.velfieldZ, 4);
		//advectPPMWGPU(m_envGrid.velfieldX, m_defaultVelX, BOUNDSVELXZ, RIGHT);
		//hipMemsetAsync(m_dummyArrayY, 0, m_params.table.totalYSize * sizeof(float), simStream);
		//advectPPMWGPU(m_envGrid.velfieldY, m_dummyArrayY, BOUNDSVELY, UP);
		//advectPPMWGPU(m_envGrid.velfieldZ, m_defaultVelZ, BOUNDSVELXZ, FORWARD);

		//multiGridKernelLauncher(initDensity, 0, m_GHeight, m_densityAir, m_envGrid.potTemp, m_envGrid.pressure, m_envGrid.Qv, m_groundGrid.P);
		//hipMemcpyAsync(m_oldDensityAir, m_densityAir, m_params.table.totalSize * sizeof(float), hipMemcpyDeviceToDevice, simStream);
		//
		//// Copy to debug array
		//hipMemcpyAsync(m_debugArray0, m_densityAir, m_params.table.totalSize * sizeof(float), hipMemcpyDeviceToDevice, simStream);

		//pressureProject(dt * speed);
		//err = hipGetLastError();
		//if (err != hipSuccess) {
		//	std::cerr << "Cuda error: " << hipGetErrorString(err) << std::endl;
		//	assert(false);
		//}
	
		//multiGridKernelLauncher(calculateNewPressure, 0, m_GHeight, m_envGrid.pressure, m_densityAir, m_envGrid.potTemp, m_envGrid.Qv, m_groundGrid.P);

		//// 3.	
		//diffuseGPU(m_envGrid.Qv, 1);//Vapor
		//advectPPMWGPU(m_envGrid.Qv, m_isentropicVapor, BOUNDSVAPOR, NONE);

		//diffuseGPU(m_envGrid.Qw, 5);//Water cloud
		//advectPPMWGPU(m_envGrid.Qw, m_dummyArrayY, BOUNDSMIXINGRATIOS, NONE);
		//
		//diffuseGPU(m_envGrid.Qc, 5);//Ice cloud
		//advectPPMWGPU(m_envGrid.Qc, m_dummyArrayY, BOUNDSMIXINGRATIOS, NONE);
		//
		//diffuseGPU(m_envGrid.Qr, 5);//Rain
		//advectPrecip(m_envGrid.Qr, 0);
		//advectPPMWGPU(m_envGrid.Qr, m_dummyArrayY, BOUNDSMIXINGRATIOS, NONE);
		//
		//diffuseGPU(m_envGrid.Qs, 5);//Snow
		//advectPrecip(m_envGrid.Qs, 1);
		//advectPPMWGPU(m_envGrid.Qs, m_dummyArrayY, BOUNDSMIXINGRATIOS, NONE);
		//
		//diffuseGPU(m_envGrid.Qi, 5);//Ice/Hail
		//advectPrecip(m_envGrid.Qi, 2);
		//advectPPMWGPU(m_envGrid.Qi, m_dummyArrayY, BOUNDSMIXINGRATIOS, NONE);

		//// 4.	
		//microPhysicsSkyGPU(dt, speed);
		//err = hipGetLastError();
		//if (err != hipSuccess) {
		//	std::cerr << "Cuda error: " << hipGetErrorString(err) << std::endl;
		//	assert(false);
		//}
	}

	// 4. -----------GRID-----------

	// Update Substeps with Courant number for next iteration.
	updateSubSteps(dt, speed);

	// Update Relexation zone
	updateRelaxationZone();
	hipStreamSynchronize(simStream);

	// Safely copy over data to our middle-man buffer
	// Check if we need to wait for render event to finish copying
	hipStreamWaitEvent(simStream, reinterpret_cast<hipEvent_t>(m_renderCopyReadyEvent), 0);
	// TODO: add copies when needing more in the rendering
	hipMemcpyAsync(m_middleManBuffer.Qw, m_envGrid.Qw, m_params.table.totalSize * sizeof(float), hipMemcpyDeviceToDevice, simStream);
	hipMemcpyAsync(m_middleManBuffer.Qr, m_envGrid.Qr, m_params.table.totalSize * sizeof(float), hipMemcpyDeviceToDevice, simStream);
	hipMemcpyAsync(m_middleManBuffer.Qs, m_envGrid.Qs, m_params.table.totalSize * sizeof(float), hipMemcpyDeviceToDevice, simStream);
	hipMemcpyAsync(m_middleManBuffer.velfieldX, m_envGrid.velfieldX, m_params.table.totalSize * sizeof(float), hipMemcpyDeviceToDevice, simStream);
	hipMemcpyAsync(m_middleManBuffer.velfieldY, m_envGrid.velfieldY, m_params.table.totalSize * sizeof(float), hipMemcpyDeviceToDevice, simStream);
	hipMemcpyAsync(m_middleManBuffer.velfieldZ, m_envGrid.velfieldZ, m_params.table.totalSize * sizeof(float), hipMemcpyDeviceToDevice, simStream);
	// Say we are ready
	hipEventRecord(reinterpret_cast<hipEvent_t>(m_simCopyReadyEvent), simStream);


	//Set editor data
	m_time += speed * dt * float(!m_pauseDiurnal);
	if (m_time > 86400.0f) m_time = 0.0f;

	m_groundChanged = false;
	m_updatingSimulation = false;
}

void environmentGPU::microPhysicsGroundGPU(const float dt, const float speed, const float irradiance)
{
	multiGridKernelLauncherGround(calculatePrecipHittingGroundMicroPhysicsGPU, 0, m_envGrid.Qv, m_envGrid.Qr, m_envGrid.Qs, m_envGrid.Qi,
		m_groundGrid.Qgr, m_groundGrid.Qgs, m_groundGrid.Qgi, dt, speed, m_groundGrid.T, m_envGrid.potTemp,
		m_densityAir, m_envGrid.pressure, m_groundGrid.P, m_envGrid.velfieldX, m_GHeight);

	multiGridKernelLauncherGround(calculateGroundMicroPhysicsGPU, 0, m_groundGrid.Qrs, m_envGrid.Qv, m_groundGrid.Qgr, m_groundGrid.Qgs, m_groundGrid.Qgi,
		dt, speed, m_groundGrid.T, m_envGrid.potTemp, m_densityAir, m_envGrid.pressure, m_groundGrid.P, m_groundGrid.t, irradiance, m_envGrid.velfieldX, m_dummyArrayGround, m_GHeight);
}

void environmentGPU::microPhysicsSkyGPU(const float dt, const float speed)
{
	//Reset
	hipMemsetAsync(m_microPhysRes, 0, sizeof(microPhysicsParams), simStream);

	int3 minPos = make_int3(m_microPhysMinPos.x, m_microPhysMinPos.y, m_microPhysMinPos.z);
	int3 maxPos = make_int3(m_microPhysMaxPos.x, m_microPhysMaxPos.y, m_microPhysMaxPos.z);

	multiGridKernelLauncherNoHalo(calculateEnvMicroPhysicsGPU, 1, m_envGrid.Qv, m_envGrid.Qw, m_envGrid.Qc, m_envGrid.Qr, m_envGrid.Qs, m_envGrid.Qi,
															dt, speed, m_envGrid.potTemp, m_densityAir, m_envGrid.pressure, m_GHeight, m_groundGrid.P,
															m_condens, m_depos, m_freeze, m_microPhysDataActive, minPos, maxPos, *m_microPhysRes);

	hipError_t err = hipGetLastError();
	if (err != hipSuccess) {
		std::cerr << "error environment.cu microPhysicsSkyGPU(): " << hipGetErrorString(err) << std::endl;
		assert(false);
	}

	//Compute heat and add it to the potTemp
	multiGridKernelLauncher(addHeatGPU, 0, m_envGrid.Qv, m_envGrid.potTemp, m_condens, m_depos, m_freeze);

	err = hipGetLastError();
	if (err != hipSuccess) {
		std::cerr << "error environment.cu microPhysicsSkyGPU() 2: " << hipGetErrorString(err) << std::endl;
		assert(false);
	}
}

void environmentGPU::diffuseGPU(float* diffuseArray, int type)
{
	// Check if the graph was initialized
    initDiffuseGPUGraph(diffuseArray, type);

	const int LOOPS = 20 / 2;  // Total loops for the Gauss-Seidel method (divided by 2 due to doing 2 times)

	for (int L = 0; L < LOOPS; L++)
	{
		// Now actually launch the graph we created
		hipGraphLaunch(reinterpret_cast<hipGraphExec_t>(m_diffuseExecutionGraphs[diffuseArray]), simStream);
	}

	hipError_t err = hipGetLastError();
	if (err != hipSuccess) {

		std::cerr << "Cuda error: " << hipGetErrorString(err) << std::endl;
		assert(false);
	}

}

void environmentGPU::initDiffuseGPUGraph(float* diffuseArray, int type)
{
    if (m_diffuseExecutionGraphs.find(diffuseArray) == m_diffuseExecutionGraphs.end())
	{
        float* defaultArray = nullptr;
        boundsEnv boundsConditions{NEUMANN, DIRICHLET, DIRICHLET};

        switch (type)
        {
            case 0:  // Temp
                defaultArray = m_isentropicTemp;
                // Sides boundaries are not actually dirichlet, but we customize inside the function for temp
                boundsConditions.ground = CUSTOM;
                boundsConditions.sides = CUSTOM;
                boundsConditions.up = CUSTOM;
                break;
            case 1:  // Vapor
                defaultArray = m_isentropicVapor;
                boundsConditions.ground = DIRICHLET;
                boundsConditions.sides = CUSTOM;
                boundsConditions.up = CUSTOM;
                break;
            case 2:  // Vel-X
                defaultArray = m_defaultVelX;
                boundsConditions.sides = CUSTOM;
                boundsConditions.up = CUSTOM;
                break;
            case 3:                      // Vel-Y
                defaultArray = nullptr;  // Not going to even use this
                boundsConditions.sides = NEUMANN;
                boundsConditions.up = DIRICHLET;
                break;
            case 4:                            // Vel-Z
                defaultArray = m_defaultVelZ;  // Not going to even use this
                boundsConditions.sides = CUSTOM;
                boundsConditions.up = CUSTOM;
                break;
            case 5:  // Default
                hipMemsetAsync(m_dummyArrayY, 0, m_params.table.totalYSize * sizeof(float), simStream);
                defaultArray = m_dummyArrayY;
                break;
        }

		// Use graphs to get rid of the overhaul between kernel launches
        // We only need to initialize the graph ones, afterwards we can reuse the graph.
        // We do need a different graph for each different array, thus we use a map
		hipGraph_t inputGraph;
		hipStreamBeginCapture(simStream, hipStreamCaptureModeGlobal);

		// Copy over the current array we are diffusing, to make sure the ghost cells are valid
		hipMemcpyAsync(m_outputArray, diffuseArray, m_params.table.totalSize * sizeof(float), hipMemcpyDeviceToDevice, simStream);

		// Diffuse using red and black (chess pattern on which cells will get executed)
		multiGridKernelLauncher(diffuseRedBlack, 1, m_groundGrid.T, m_envGrid.pressure, m_groundGrid.P, defaultArray, diffuseArray, m_outputArray, m_dtStor, type, boundsConditions, true, m_neighbourData);
		multiGridKernelLauncher(diffuseRedBlack, 1, m_groundGrid.T, m_envGrid.pressure, m_groundGrid.P, defaultArray, diffuseArray, m_outputArray, m_dtStor, type, boundsConditions, false, m_neighbourData);
		multiGridKernelLauncher(diffuseRedBlack, 1, m_groundGrid.T, m_envGrid.pressure, m_groundGrid.P, defaultArray, m_outputArray, diffuseArray, m_dtStor, type, boundsConditions, true, m_neighbourData);
		multiGridKernelLauncher(diffuseRedBlack, 1, m_groundGrid.T, m_envGrid.pressure, m_groundGrid.P, defaultArray, m_outputArray, diffuseArray, m_dtStor, type, boundsConditions, false, m_neighbourData);

		//diffuseRedBlack <<<m_gridDim, m_blockDim, sharedDataSize, simStream >>> (m_params.table, 0, m_groundGrid.T, m_envGrid.pressure, m_groundGrid.P, defaultArray, m_array, m_outputArray, m_singleStor0, type, boundsConditions, true, m_neighbourData);
		//diffuseRedBlack <<<m_gridDim, m_blockDim, sharedDataSize, simStream >>> (m_params.table, 0, m_groundGrid.T, m_envGrid.pressure, m_groundGrid.P, defaultArray, m_array, m_outputArray, m_singleStor0, type, boundsConditions, false, m_neighbourData);
		//
		////Switch output and input around
		//diffuseRedBlack <<<m_gridDim, m_blockDim, sharedDataSize, simStream >>> (m_params.table, 0, m_groundGrid.T, m_envGrid.pressure, m_groundGrid.P, defaultArray, m_outputArray, m_array, m_singleStor0, type, boundsConditions, true, m_neighbourData);
		//diffuseRedBlack <<<m_gridDim, m_blockDim, sharedDataSize, simStream >>> (m_params.table, 0, m_groundGrid.T, m_envGrid.pressure, m_groundGrid.P, defaultArray, m_outputArray, m_array, m_singleStor0, type, boundsConditions, false, m_neighbourData);

		hipGraphExec_t newGraph;
		hipStreamEndCapture(simStream, &inputGraph);
		hipGraphInstantiateWithFlags(&newGraph, inputGraph, 0);
		hipGraphDestroy(inputGraph);
		m_diffuseExecutionGraphs[diffuseArray] = reinterpret_cast<hipGraphExec*>(newGraph);

        hipError_t err = hipGetLastError();
        if (err != hipSuccess)
        {
            std::cerr << "Cuda error: " << hipGetErrorString(err) << std::endl;
            assert(false);
        }
	}

}

void environmentGPU::advectGroundWater()
{
	multiGridKernelLauncherGround(advectGroundWaterGPU, 2, m_GHeight, m_groundGrid.Qrs, m_groundGrid.Qgr);
}

void environmentGPU::setTempsAtGround()
{
	multiGridKernelLauncherGround(setTempsAtGroundGPU, 0, m_GHeight, m_envGrid.potTemp, m_groundGrid.T, m_envGrid.pressure, m_groundGrid.P);
}

void environmentGPU::advectPPMWGPU(float* advectArray, const float* defaultVal, boundsEnv boundsVal, direction windDir)
{
	//Create events to track time taking of parts
	//cudaEvent_t start;
	//cudaEvent_t stop;
	//cudaEventCreate(&start);
	//cudaEventCreate(&stop);
	//cudaEventRecord(start);

	for (int i = 0; i < m_params.table.grids; i++)
	{
		// Check if graph is initialized
		initAdvectPPMWGPUGraph(i, advectArray, defaultVal, boundsVal, windDir);
	}

	//Reset data
	hipMemsetAsync(m_outputArray, 0, m_params.table.totalSize * sizeof(float), simStream);
	hipMemsetAsync(m_stor0, 0, m_params.table.totalSize * sizeof(float), simStream);
	multiGridKernelLauncherY(setToValue, 0, m_dummyArrayY2, 1.0f, false, true);


	for (int i = 0; i < m_params.table.grids; i++)
	{
		for (int s = 0; s < m_subStepsGrids[i]; s++)
		{
			// Now actually launch the graph we created
			hipGraphLaunch(reinterpret_cast<hipGraphExec_t>(m_advectExecutionGraphs[(std::pair(advectArray, i))]), simStream);
		}
	}

	//cudaFuncAttributes attr;
	//cudaFuncGetAttributes(&attr, advectPPMZ);
	//printf("Registers used in kernel per thread: %d\n", attr.numRegs);
	//hipDeviceSynchronize();

	hipError_t err = hipGetLastError();
	if (err != hipSuccess) {

		std::cerr << "CUDA error: " << hipGetErrorString(err) << std::endl;
		assert(false);
	}


	//End recording and record time
	//cudaEventRecord(stop);
	//cudaStreamSynchronize(0);
	//float elapsedTime;
	//cudaEventElapsedTime(&elapsedTime, start, stop);
	//std::cout << "Execution time: " << elapsedTime << " ms" << std::endl;
	//cudaEventDestroy(start);
	//cudaEventDestroy(stop);
}

void environmentGPU::initAdvectPPMWGPUGraph(int level, float* advectArray, const float* defaultVal, boundsEnv boundsVal, direction windDir)
{
    if (m_advectExecutionGraphs.find(std::pair(advectArray, level)) == m_advectExecutionGraphs.end())
	{
        // Use graphs to get rid of the overhaul between kernel launches
        // We only need to initialize the graph ones, afterwards we can reuse the graph.
        // We do need a different graph for each different array, thus we use a map
		hipGraph_t inputGraph;

		hipStreamBeginCapture(simStream, hipStreamCaptureModeGlobal);

		// We advect the default value and density. 
		// After each time we advect, we need to divide by the density, this is to make sure any errors that accumulate are immediately resolved.
		// Using half x, half y and full z, we use second order accuracy, making sure we treat x, y and z equally. 

		// Using strang method
		// Also used in flash https://flash.rochester.edu/site/flashcode/user_support/flash2_users_guide/docs/FLASH2.5/flash2_ug.pdf
		// in 6.1.3, strang is done using X, Y, Z, then another timestep for Z, Y, X. Combining that in 1 timestep, we can do:
		// 0.5X, 0.5Y, Z, 0.5Y, 0.5X


		dim3 gridDim = dim3(m_params.dataLaunch[level].gridDimX, m_params.dataLaunch[level].gridDimY, m_params.dataLaunch[level].gridDimZ);
		dim3 blockDim = dim3(m_params.dataLaunch[level].blockDimX, m_params.dataLaunch[level].blockDimY, m_params.dataLaunch[level].blockDimZ);
		unsigned int sharedDataSize = (blockDim.x + 2) * (blockDim.y + 2) * sizeof(float);

		// Its kernel time, advecting 2 times half X, 2 times half Y and 1 time Z
		hipError_t err = hipGetLastError();
		if (err != hipSuccess) {
			std::cerr << "Cuda error: " << hipGetErrorString(err) << std::endl;
			assert(false);
		}
		//------------------------------ 0.5 X -----------------------------------

		//First advect density and array on half X
		advectPPMX<<<gridDim, blockDim, sharedDataSize, simStream>>>(m_params.table, level, m_density, m_stor0, m_dummyArrayY2, m_envGrid.velfieldX, m_defaultVelX, m_neighbourData, m_GHeight, boundsVal, &m_subDtGrids[level], NONE);
		advectPPMX<<<gridDim, blockDim, sharedDataSize, simStream>>>(m_params.table, level, advectArray, m_outputArray, defaultVal, m_envGrid.velfieldX, m_defaultVelX, m_neighbourData, m_GHeight, boundsVal, &m_subDtGrids[level], windDir);
		//advectPPMX <<<m_gridDim, m_blockDim, sharedDataSize, simStream >>> (m_params.table, 0, m_density, m_stor0, m_dummyArrayY2, m_envGrid.velfieldX, m_neighbourData, m_GHeight, boundsVal, m_singleStor0);
		//advectPPMX <<<m_gridDim, m_blockDim, sharedDataSize, simStream >>> (m_params.table, 0, advectArray, m_outputArray, defaultVal, m_envGrid.velfieldX, m_neighbourData, m_GHeight, boundsVal, m_singleStor0);
		err = hipGetLastError();
		if (err != hipSuccess) {
			std::cerr << "Cuda error: " << hipGetErrorString(err) << std::endl;
			assert(false);
		}
		//Divide to get them both up to speed
		divideValues<<<gridDim, blockDim, 0, simStream>>>(m_params.table, level, m_outputArray, m_stor0);
		setToValue<<<gridDim, blockDim, 0, simStream>>>(m_params.table, level, m_density, 1.0f, false, false);
		//divideValuesFull <<<m_gridDim, m_blockDim, 0, simStream >>> (size, m_outputArray, m_stor0);
		//setToValueManual <<<m_params.table.grid[0].sizeY, m_params.table.grid[0].sizeX, 0, simStream >>> (size, m_density, 1.0f, m_params.table.grid[0].sizeZ, 0);

		//------------------------------ 0.5 Y -----------------------------------
		err = hipGetLastError();
		if (err != hipSuccess) {
			std::cerr << "Cuda error: " << hipGetErrorString(err) << std::endl;
			assert(false);
		}
		//Switch blocks and threads around (x and y are swapped)
		//Also input and output are swapped because of previous result
		advectPPMY << <gridDim, blockDim, sharedDataSize, simStream >> > (m_params.table, level, m_density, m_stor0, m_dummyArrayY2, m_envGrid.velfieldY, m_neighbourData, m_GHeight, boundsVal, &m_subDtGrids[level], NONE);
		err = hipGetLastError();
		if (err != hipSuccess) {
			std::cerr << "Cuda error: " << hipGetErrorString(err) << std::endl;
			assert(false);
		}
		advectPPMY << <gridDim, blockDim, sharedDataSize, simStream >> > (m_params.table, level, m_outputArray, advectArray, defaultVal, m_envGrid.velfieldY, m_neighbourData, m_GHeight, boundsVal, &m_subDtGrids[level], windDir);
		//advectPPMY <<<m_gridDim, m_blockDim, sharedDataSize, simStream >>> (m_params.table, 0, m_density, m_stor0, m_dummyArrayY2, m_envGrid.velfieldY, m_neighbourData, m_GHeight, boundsVal, m_singleStor0);
		//advectPPMY <<<m_gridDim, m_blockDim, sharedDataSize, simStream >>> (m_params.table, 0, m_outputArray, advectArray, defaultVal, m_envGrid.velfieldY, m_neighbourData, m_GHeight, boundsVal, m_singleStor0);
		err = hipGetLastError();
		if (err != hipSuccess) {
			std::cerr << "Cuda error: " << hipGetErrorString(err) << std::endl;
			assert(false);
		}
		//Divide to get them both up to speed
		divideValues << <gridDim, blockDim, 0, simStream >> > (m_params.table, level, advectArray, m_stor0);
		setToValue << <gridDim, blockDim, 0, simStream >> > (m_params.table, level, m_density, 1.0f, false, false);
		//divideValuesFull <<<m_gridDim, m_blockDim, 0, simStream >>> (size, advectArray, m_stor0);
		//setToValueManual <<<m_params.table.grid[0].sizeY, m_params.table.grid[0].sizeX, 0, simStream >>> (size, m_density, 1.0f, m_params.table.grid[0].sizeZ, 0);

		//------------------------------ 1.0 Z -----------------------------------

		advectPPMZ << <gridDim, blockDim, 0, simStream >> > (m_params.table, level, m_density, m_stor0, m_dummyArrayY2, m_envGrid.velfieldZ, m_defaultVelZ, m_neighbourData, m_GHeight, boundsVal, &m_subDtGrids[level], NONE);
		advectPPMZ << <gridDim, blockDim, 0, simStream >> > (m_params.table, level, advectArray, m_outputArray, defaultVal, m_envGrid.velfieldZ, m_defaultVelZ, m_neighbourData, m_GHeight, boundsVal, &m_subDtGrids[level], windDir);
		//advectPPMZ <<<m_gridDim, m_blockDim, 0, simStream >>> (m_params.table, 0, m_density, m_stor0, m_dummyArrayY2, m_envGrid.velfieldZ, m_neighbourData, m_GHeight, boundsVal, m_singleStor0);
		//advectPPMZ <<<m_gridDim, m_blockDim, 0, simStream >>> (m_params.table, 0, advectArray, m_outputArray, defaultVal, m_envGrid.velfieldZ, m_neighbourData, m_GHeight, boundsVal, m_singleStor0);

		divideValues << <gridDim, blockDim, 0, simStream >> > (m_params.table, level, m_outputArray, m_stor0);
		setToValue << <gridDim, blockDim, 0, simStream >> > (m_params.table, level, m_density, 1.0f, false, false);
		//divideValuesFull <<<m_gridDim, m_blockDim, 0, simStream >>> (size, m_outputArray, m_stor0);
		//setToValueManual <<<m_params.table.grid[0].sizeY, m_params.table.grid[0].sizeX, 0, simStream >>> (size, m_density, 1.0f, m_params.table.grid[0].sizeZ, 0);

		//------------------------------ 0.5 Y -----------------------------------

		advectPPMY << <gridDim, blockDim, sharedDataSize, simStream >> > (m_params.table, level, m_density, m_stor0, m_dummyArrayY2, m_envGrid.velfieldY, m_neighbourData, m_GHeight, boundsVal, &m_subDtGrids[level], NONE);
		advectPPMY << <gridDim, blockDim, sharedDataSize, simStream >> > (m_params.table, level, m_outputArray, advectArray, defaultVal, m_envGrid.velfieldY, m_neighbourData, m_GHeight, boundsVal, &m_subDtGrids[level], windDir);
		//advectPPMY <<<m_gridDim, m_blockDim, sharedDataSize, simStream >>> (m_params.table, 0, m_density, m_stor0, m_dummyArrayY2, m_envGrid.velfieldY, m_neighbourData, m_GHeight, boundsVal, m_singleStor0);
		//advectPPMY <<<m_gridDim, m_blockDim, sharedDataSize, simStream >>> (m_params.table, 0, m_outputArray, advectArray, defaultVal, m_envGrid.velfieldY, m_neighbourData, m_GHeight, boundsVal, m_singleStor0);

		divideValues << <gridDim, blockDim, 0, simStream >> > (m_params.table, level, advectArray, m_stor0);
		setToValue << <gridDim, blockDim, 0, simStream >> > (m_params.table, level, m_density, 1.0f, false, false);
		//divideValuesFull<<<m_gridDim, m_blockDim, 0, simStream>>>(size, advectArray, m_stor0);
		//setToValueManual <<<m_params.table.grid[0].sizeY, m_params.table.grid[0].sizeX, 0, simStream >>> (size, m_density, 1.0f, m_params.table.grid[0].sizeZ, 0);

		//------------------------------ 0.5 X -----------------------------------
		
		advectPPMX << <gridDim, blockDim, sharedDataSize, simStream >> > (m_params.table, level, m_density, m_stor0, m_dummyArrayY2, m_envGrid.velfieldX, m_defaultVelX, m_neighbourData, m_GHeight, boundsVal, &m_subDtGrids[level], NONE);
		advectPPMX << <gridDim, blockDim, sharedDataSize, simStream >> > (m_params.table, level, advectArray, m_outputArray, defaultVal, m_envGrid.velfieldX, m_defaultVelX, m_neighbourData, m_GHeight, boundsVal, &m_subDtGrids[level], windDir);
		//advectPPMX <<<m_gridDim, m_blockDim, sharedDataSize, simStream >>> (m_params.table, 0, m_density, m_stor0, m_dummyArrayY2, m_envGrid.velfieldX, m_neighbourData, m_GHeight, boundsVal, m_singleStor0);
		//advectPPMX <<<m_gridDim, m_blockDim, sharedDataSize, simStream >>> (m_params.table, 0, advectArray, m_outputArray, defaultVal, m_envGrid.velfieldX, m_neighbourData, m_GHeight, boundsVal, m_singleStor0);
		
		divideValues << <gridDim, blockDim, 0, simStream >> > (m_params.table, level, m_outputArray, m_stor0);
		setToValue << <gridDim, blockDim, 0, simStream >> > (m_params.table, level, m_density, 1.0f, false, false);
		//divideValuesFull<<<m_gridDim, m_blockDim, 0, simStream>>>(size, m_outputArray, m_stor0);
		//setToValueManual <<<m_params.table.grid[0].sizeY, m_params.table.grid[0].sizeX, 0, simStream >>> (size, m_density, 1.0f, m_params.table.grid[0].sizeZ, 0);

		//Switch over input and output for our next iteration or return result.
		hipMemcpyAsync(&advectArray[m_params.table.grid[level].idxOffset], &m_outputArray[m_params.table.grid[level].idxOffset], m_params.table.grid[level].size * sizeof(float), hipMemcpyDeviceToDevice, simStream);

		hipGraphExec_t newGraphExec;
		hipStreamEndCapture(simStream, &inputGraph);
		hipGraphInstantiateWithFlags(&newGraphExec, inputGraph, 0);
		hipGraphDestroy(inputGraph);
		m_advectExecutionGraphs[(std::pair(advectArray, level))] = reinterpret_cast<hipGraphExec*>(newGraphExec); // Add new graph

		// Check error
		hipStreamSynchronize(simStream);
		err = hipGetLastError();
		if (err != hipSuccess) {
			std::cerr << "Cuda error: " << hipGetErrorString(err) << std::endl;
			assert(false);
		}
	}
}

void environmentGPU::advectPrecip(float* array, const int fallVelType)
{
	// Substeps based on highest courant number
	// This is to make sure that the advecting value can not pass over 1 cell, for example:
	// If velocity is too high, the value actually never passes this cell in one time frame but passes over.
	// To fix this we use sub-steps.

	//Advect precip for the substeps.
	for (int i = 0; i < m_params.table.grids; i++)
	{
		dim3 gridDim = dim3(m_params.dataLaunch[i].gridDimX, m_params.dataLaunch[i].gridDimY, m_params.dataLaunch[i].gridDimZ);
		dim3 blockDim = dim3(m_params.dataLaunch[i].blockDimX, m_params.dataLaunch[i].blockDimY, m_params.dataLaunch[i].blockDimZ);

		for (int s = 0; s < m_subStepsGrids[i]; s++)
		{
			advectPrecipGPU<<<gridDim, blockDim, 0, simStream>>>(m_params.table, 0, m_GHeight, array, m_neighbourData, m_envGrid.potTemp, m_envGrid.Qv, m_envGrid.pressure, m_groundGrid.P, fallVelType, &m_subDtGrids[i]);
		}
	}
}

void environmentGPU::pressureProject(const float dt)
{
	multiGridKernelLauncherY(setToValue, 0, m_dummyArrayY2, 1.0f, false, true);

	// Update relaxation zone already.
	multiGridKernelLauncher(updateRelaxZone, 1, m_densityAir, m_dummyArrayY2, m_neighbourData, BOUNDSTEMP, NONE);
	multiGridKernelLauncher(updateRelaxZone, 1, m_envGrid.velfieldX, m_defaultVelX, m_neighbourData, BOUNDSVELXZ, RIGHT);
	multiGridKernelLauncher(updateRelaxZone, 1, m_envGrid.velfieldY, nullptr, m_neighbourData, BOUNDSVELY, UP);
	multiGridKernelLauncher(updateRelaxZone, 1, m_envGrid.velfieldZ, m_defaultVelX, m_neighbourData, BOUNDSVELXZ, FORWARD);


	//Should not be needed if handled correctly in advection and other velocity updates?
	multiGridKernelLauncherY(resetVelPressProj, 0, m_GHeight, m_neighbourData, m_envGrid.velfieldX, m_defaultVelX, m_envGrid.velfieldY, m_envGrid.velfieldZ, m_defaultVelZ);

	//Initialize A and precon every frame due to changed based on density
	multiGridKernelLauncher(initAMatrix, 1, m_GHeight, m_A, m_neighbourData, m_densityAir, m_dummyArrayY2);

	//cudaFuncAttributes attr;
	//cudaFuncGetAttributes(&attr, initAMatrix);
	//printf("Registers used in kernel per thread: %d\n", attr.numRegs);

	hipError_t err = hipGetLastError();
	if (err != hipSuccess) {

		std::cerr << "CUDA error: " << hipGetErrorString(err) << std::endl;
		assert(false);
	}

	multiGridKernelLauncher(initPrecon, 0, m_GHeight, m_precon, m_A);

	//Actual pressure project
	calculatePressureProject(dt);

	// Update the pressure and set new density
	multiGridKernelLauncher(updatePressure, 0, m_GHeight, m_envGrid.pressure, m_outputArray);
	multiGridKernelLauncher(initDensity, 0, m_GHeight, m_densityAir, m_envGrid.potTemp, m_envGrid.pressure, m_envGrid.Qv, m_groundGrid.P);


	//Debug
	//Game.Editor().setDebugValueNum(m_outputArray, 2);
	err = hipGetLastError();
	if (err != hipSuccess) {
		std::cerr << "Cuda error: " << hipGetErrorString(err) << std::endl;
		assert(false);
	}

	//Apply calculate pressure to velocity field
	multiGridKernelLauncher(applyPresProjGPU, 0, m_GHeight, m_outputArray, m_neighbourData, m_envGrid.velfieldX, m_envGrid.velfieldY, m_envGrid.velfieldZ,
														m_densityAir, m_envGrid.pressure, dt, m_stor0);
	//hipDeviceSynchronize();

	//Game.Editor().setDebugValueNum(m_stor0, 1);

	err = hipGetLastError();
	if (err != hipSuccess) {
		std::cerr << "Cuda error: " << hipGetErrorString(err) << std::endl;
		assert(false);
	}
}

void environmentGPU::calculatePressureProject(const float )
{	
	//const float tolValue = 1e-5f;
	const int MAXITERATION = 50;
	//float maxr = 0.0f;

	//m_stor0 = divergence
	//m_stor1 = z
	//m_stor2 = s
	
	//Reset values
	hipMemsetAsync(m_stor0, 0, m_params.table.totalSize * sizeof(float), simStream);
	hipMemsetAsync(m_stor1, 0, m_params.table.totalSize * sizeof(float), simStream);
	hipMemsetAsync(m_stor2, 0, m_params.table.totalSize * sizeof(float), simStream);
	// If ground changed we do not want to use previous guess since that is all wrong
	if (m_groundChanged) hipMemsetAsync(m_outputArray, 0, m_params.table.totalSize * sizeof(float), simStream);
	else hipMemcpyAsync(m_outputArray, m_storPres, m_params.table.totalSize * sizeof(float), hipMemcpyDeviceToDevice, simStream); // Starting with previous result
	hipMemsetAsync(m_singleStor0, 0, sizeof(float), simStream);
	hipMemsetAsync(m_sigma0, 0, sizeof(float), simStream);
	hipMemsetAsync(m_sigma1, 0, sizeof(float), simStream);

	//Divergence
	multiGridKernelLauncher(calculateDivergenceGPU, 1, m_GHeight, m_stor0, m_neighbourData, m_envGrid.velfieldX, m_defaultVelX, m_envGrid.velfieldY, m_envGrid.velfieldZ, m_defaultVelZ, m_densityAir, m_oldDensityAir, m_dummyArrayY2);	

	if (!m_groundChanged)
	{
		// Set initial residual vector guess r = d - Ap
		multiGridKernelLauncher(applyAGPU, 1, m_stor1, m_storPres, m_neighbourData, m_A);
		multiGridKernelLauncher(subtractArray, 1, m_stor0, m_stor1);
	}

	hipError_t err = hipGetLastError();
	if (err != hipSuccess) {

		std::cerr << "CUDA error: " << hipGetErrorString(err) << std::endl;
		assert(false);
	}

	//Debug
	//hipDeviceSynchronize();
	//Game.Editor().setDebugValueNum(m_stor0, 2, simStream);

	//Check max divergence (Not really needed)
	//dim3 shortBlockDim = m_blockDim;
	//shortBlockDim.z = 1;
	//getMaxValue <<<m_gridDim, shortBlockDim, sharedDataSizeNoHalo, simStream >>> (m_params.table, 0, m_GHeight, m_singleStor0, m_stor0);
	////hipDeviceSynchronize();
	//hipMemcpyAsync(&maxr, m_singleStor0, sizeof(float), hipMemcpyDeviceToHost, simStream);
	//hipStreamSynchronize(simStream); // Synchronize host copy
	//if (maxr == 0.0f) return;
	//printf("init r value: %e\n", maxr);

	multiGridKernelLauncher(applyPreconditionerGPU, 0, m_GHeight, m_stor1, m_precon, m_stor0, m_A);
	hipMemcpyAsync(m_stor2, m_stor1, m_params.table.totalSize * sizeof(float), hipMemcpyDeviceToDevice, simStream);
	multiGridKernelLauncherNoHalo(dotProductGPU, 1, m_GHeight, m_sigma0, m_stor1, m_stor0);

	//hipDeviceSynchronize();

	// Check if we need to initialize the graph
	initPressureProjectGraph();


	for (int i = 0; i < MAXITERATION; i++) // TODO: MAXITERATION
	{
		hipGraphLaunch(reinterpret_cast<hipGraphExec_t>(m_pressureprojectExecutionGraph), simStream);

		//// Same bounds as density since A = density
		//applyAGPU<<<m_gridDim, m_blockDim, sharedDataSize >>>(m_stor1, m_stor2, m_neighbourData, m_A);
		////hipDeviceSynchronize();

		//dotProductGPU <<<m_gridDim, m_blockDim, sharedDataSizeNoHalo >>> (m_sigma1, m_stor1, m_stor2);
		////hipDeviceSynchronize();

		////Update the pressure (output) and divergence
		//updatePandDiv <<<m_gridDim, m_blockDim >>> (m_sigma0, m_sigma1, m_outputArray, m_stor0, m_stor2, m_stor1);
		////hipDeviceSynchronize();

		////Check max divergence
		//cudaMemset(m_singleStor0, 0, sizeof(float));
		//getMaxValue <<<m_gridDim, m_blockDim, sharedDataSizeNoHalo >>> (m_singleStor0, m_stor0);
		////hipDeviceSynchronize();
		////cudaMemcpy(&maxr, m_singleStor0, sizeof(float), cudaMemcpyDeviceToHost);
		////if (maxr <= tolValue)
		////{
		////	printf("Iterations pressure projection: %i\n", i);
		////	return;
		////}

		//applyPreconditionerGPU <<<m_gridDim, m_blockDim >>> (m_stor1, m_precon, m_stor0, m_A);

		////hipDeviceSynchronize();

		////Dotproduct
		//cudaMemset(m_sigma1, 0, sizeof(float));
		//dotProductGPU <<<m_gridDim, m_blockDim, sharedDataSizeNoHalo >>> (m_sigma1, m_stor1, m_stor0);
		////hipDeviceSynchronize();

		////Set values and set search vector
		//endIteration <<<m_gridDim, m_blockDim >>> (m_sigma0, m_sigma1, m_stor2, m_stor1);

		//cudaMemset(m_sigma1, 0, sizeof(float));

		//hipDeviceSynchronize();
	}

	// Check r
	//cudaMemsetAsync(m_singleStor0, 0, sizeof(float), stream1);
	//getMaxValue <<<m_gridDim, m_blockDim, sharedDataSizeNoHalo, stream1 >>> (m_singleStor0, m_stor0);
	//////hipDeviceSynchronize();
	//cudaMemcpyAsync(&maxr, m_singleStor0, sizeof(float), cudaMemcpyDeviceToHost, stream1);
	//printf("r value: %e\n", maxr);


	//Game.Editor().setDebugValueNum(m_outputArray, 1);

	// Set our next initial pressure guess. 
	hipMemcpyAsync(m_storPres, m_outputArray, m_params.table.totalSize * sizeof(float), hipMemcpyDeviceToDevice, simStream);
	
	//printf("Max iterations reached!\n");
}

void environmentGPU::initPressureProjectGraph()
{
    if (!m_pressureprojectExecutionGraph)
    {

		// Use graphs to get rid of the overhaul between kernel launches
        // We only need to initialize the graph ones, afterwards we can reuse the graph.
        hipGraph_t inputGraph;
        hipStreamBeginCapture(simStream, hipStreamCaptureModeGlobal);

		multiGridKernelLauncher(applyAGPU, 1, m_stor1, m_stor2, m_neighbourData, m_A);
		multiGridKernelLauncherNoHalo(dotProductGPU, 1, m_GHeight, m_sigma1, m_stor1, m_stor2);
		multiGridKernelLauncher(updatePandDiv, 0, m_GHeight, m_sigma0, m_sigma1, m_outputArray, m_stor0, m_stor2, m_stor1);

        // cudaMemsetAsync(m_singleStor0, 0, sizeof(float), simStream);
        // getMaxValue <<<m_gridDim, m_blockDim, sharedDataSizeNoHalo, simStream >>> (m_singleStor0, m_stor0);
        ////hipDeviceSynchronize();
        // cudaMemcpyAsync(&maxr, m_singleStor0, sizeof(float), cudaMemcpyDeviceToHost, simStream);
        // if (maxr <= tolValue)
        //{
        //	printf("Iterations pressure projection lower than max\n");
        //	//return;
        // }

		multiGridKernelLauncher(applyPreconditionerGPU, 0, m_GHeight, m_stor1, m_precon, m_stor0, m_A);
        hipMemsetAsync(m_sigma1, 0, sizeof(float), simStream);
		multiGridKernelLauncherNoHalo(dotProductGPU, 1, m_GHeight, m_sigma1, m_stor1, m_stor0);
		multiGridKernelLauncher(endIteration, 0, m_GHeight, m_sigma0, m_sigma1, m_stor2, m_stor1);
        hipMemsetAsync(m_sigma1, 0, sizeof(float), simStream);

        hipStreamEndCapture(simStream, &inputGraph);
        hipGraphInstantiateWithFlags(reinterpret_cast<hipGraphExec_t*>(&m_pressureprojectExecutionGraph), inputGraph, 0);
        hipGraphDestroy(inputGraph);
    }
}

float environmentGPU::irridianceGPU()
{
	//Calculates the total energy from the sun at a specific spot
	//Using formulas from https://tc.copernicus.org/articles/17/211/2023/
	float Gs = 1361.0f * m_sunStrength; // Solar constant in W/m-2
	float rd = 1 + 0.034f * cosf(2 * 3.14159265359f * m_day / 365); //Relative distance to the sun
	float sd = 0.409f * sinf(2 * 3.14159265359f / 365 * (m_day - 81)); //Solar diclenation with spring equinox on day 81
	const float timeHour = m_time / 3600;
	const float longitudeRad = glm::radians(m_longitude);

	float solarRad = (timeHour - (m_hourOfSunrise + m_dayLightDuration / 2.0f)) * (3.14159265359f / 12.0f); //Convert time to noon to radians.
	//Get amount of W/m-2 at this time of the day.
	return std::max(0.0f, Gs * rd * (sinf(longitudeRad) * sinf(sd) + cosf(longitudeRad) * cosf(sd) * cosf(solarRad)));
}

void environmentGPU::groundCoverageFactor()
{
	multiGridKernelLauncherGround(calculateCloudCoverGPU, 0, m_dummyArrayGround, m_envGrid.Qc, m_envGrid.Qw, m_GHeight);
}

void environmentGPU::updateGroundTemps(const float irridiance)
{
	multiGridKernelLauncherGround(calculateGroundTempGPU, 0, m_groundGrid.T, irridiance, m_dummyArrayGround);
}

void environmentGPU::calculateBuoyancy()
{
	multiGridKernelLauncher(buoyancyGPU, 2, m_GHeight, m_envGrid.velfieldY, m_neighbourData, m_envGrid.potTemp, m_envGrid.Qv, m_envGrid.Qr, m_envGrid.Qs, m_envGrid.Qi,
		m_isentropicTemp, m_isentropicVapor, m_envGrid.pressure, m_groundGrid.P, m_stor0);

	//Set debug array
	hipMemcpyAsync(m_debugArray1, m_stor0, m_params.table.totalSize * sizeof(float), cudaMemcpyDeviceToDevice, simStream);

	hipError_t err = hipGetLastError();
	if (err != hipSuccess) {

		std::cerr << "Cuda error: " << hipGetErrorString(err) << std::endl;
		assert(false);
	}
}

void environmentGPU::calculateMaxVelocity()
{
	hipMemsetAsync(m_storGrid3, 0, m_params.table.grids * sizeof(float), simStream);
	multiGridKernelLauncherNoHalo(getMaxValue, 1, m_GHeight, m_envGrid.velfieldX, m_storGrid3);
	multiGridKernelLauncherNoHalo(getMaxValue, 1, m_GHeight, m_envGrid.velfieldY, m_storGrid3);
	multiGridKernelLauncherNoHalo(getMaxValue, 1, m_GHeight, m_envGrid.velfieldZ, m_storGrid3);
	hipMemcpyAsync(m_maxVelGrids, m_storGrid3, m_params.table.grids * sizeof(float), hipMemcpyDeviceToHost, simStream);
	// Say we finished with our max velocity update so the next time we can update the host side with (hopefully) no delay
	hipEventRecord(reinterpret_cast<hipEvent_t>(m_maxVelEvent), simStream);
}

void environmentGPU::updateSubSteps(const float dt, const float speed)
{
	// Substeps based on highest courant number
	// This is to make sure that the advecting value can not pass over 1 cell, for example:
	// If velocity is too high, the value actually never passes this cell in one time frame but passes over.
	// To fix this we use sub-steps.

	// If not yet initialized, we do have to wait.
	if (!m_maxVelInit)
	{
		calculateMaxVelocity();
		m_maxVelInit = true;
	}

	// Wait for the previous max vel to finish, though, it should be finished by now
	// This means our host values are written down and we can access them
	hipEventSynchronize(reinterpret_cast<hipEvent_t>(m_maxVelEvent));

	float dtSubs[MAXGRIDRESOLUTIONS];
	const float safetyMax = 1.25f; // We use previous max velocity, so we apply a safety multiplier. 

	for (int i = 0; i < m_params.table.grids; i++)
	{
		const float C = (m_maxVelGrids[i] * safetyMax + 1e-6f) * dt / m_params.table.grid[i].voxelSize;
		const float MAXSUBSTEPS = 100;

		m_subStepsGrids[i] = int(fminf(ceilf(fabsf(C)), MAXSUBSTEPS));
		dtSubs[i] = dt / (m_subStepsGrids[i] + 1e-32f);
		if (C > 25)
		{
			printf("WARNING: Courant number is high: %f, increase size of voxels or decrease timesteps, %f, %i\n", C, dtSubs[i], m_subStepsGrids[i]);
		}
		hipMemcpyAsync(m_subDtGrids, dtSubs, m_params.table.grids * sizeof(float), hipMemcpyHostToDevice, simStream);
	}

	calculateMaxVelocity();
}

void environmentGPU::updateRelaxationZone()
{
	//multiGridKernelLauncher(updateRelaxZone, 1, m_envGrid.Qv, m_isentropicVapor, m_neighbourData, BOUNDSVAPOR, NONE);
	//multiGridKernelLauncher(updateRelaxZone, 1, m_envGrid.Qw, nullptr, m_neighbourData, BOUNDSMIXINGRATIOS, NONE);
	//multiGridKernelLauncher(updateRelaxZone, 1, m_envGrid.Qc, nullptr, m_neighbourData, BOUNDSMIXINGRATIOS, NONE);
	//multiGridKernelLauncher(updateRelaxZone, 1, m_envGrid.Qr, nullptr, m_neighbourData, BOUNDSMIXINGRATIOS, NONE);
	//multiGridKernelLauncher(updateRelaxZone, 1, m_envGrid.Qs, nullptr, m_neighbourData, BOUNDSMIXINGRATIOS, NONE);
	//multiGridKernelLauncher(updateRelaxZone, 1, m_envGrid.Qi, nullptr, m_neighbourData, BOUNDSMIXINGRATIOS, NONE);
	multiGridKernelLauncher(updateRelaxZone, 1, m_envGrid.potTemp, m_isentropicTemp, m_neighbourData, BOUNDSTEMP, NONE);
	//multiGridKernelLauncher(updateRelaxZone, 1, m_envGrid.velfieldX, m_defaultVelX, m_neighbourData, BOUNDSVELXZ, RIGHT);
	//multiGridKernelLauncher(updateRelaxZone, 1, m_envGrid.velfieldY, nullptr, m_neighbourData, BOUNDSVELY, UP);
	//multiGridKernelLauncher(updateRelaxZone, 1, m_envGrid.velfieldZ, m_defaultVelX, m_neighbourData, BOUNDSVELXZ, FORWARD);
	//multiGridKernelLauncher(updateRelaxZone, 1, m_envGrid.pressure, m_defaultPressure, m_neighbourData, BOUNDSPRESPROJ, NONE);

	multiGridKernelLauncherGround(updateRelaxZoneGround, 1, m_groundGrid.Qrs, 0.001f, NEUMANN);
	multiGridKernelLauncherGround(updateRelaxZoneGround, 1, m_groundGrid.Qgr, 0.0f, DIRICHLET);
	multiGridKernelLauncherGround(updateRelaxZoneGround, 1, m_groundGrid.Qgs, 0.0f, DIRICHLET);
	multiGridKernelLauncherGround(updateRelaxZoneGround, 1, m_groundGrid.Qgi, 0.0f, DIRICHLET);
	multiGridKernelLauncherGround(updateRelaxZoneGround, 1, m_groundGrid.P, 1000.0f, CUSTOM);
	multiGridKernelLauncherGround(updateRelaxZoneGround, 1, m_groundGrid.T, 273.15f, CUSTOM);
}

bool environmentGPU::isGround(int x, int y)
{
	return y <= m_GHeight[x];
}

float* environmentGPU::getParamArray(parameter type)
{
	switch (type)
	{
	case POTTEMP:
		return m_envGrid.potTemp;
		break;
	case QV:
		return m_envGrid.Qv;
		break;
	case QW:
		return m_envGrid.Qw;
		break;
	case QC:
		return m_envGrid.Qc;
		break;
	case QR:
		return m_envGrid.Qr;
		break;
	case QS:
		return m_envGrid.Qs;
		break;
	case QI:
		return m_envGrid.Qi;
		break;
	case WINDX:
		return m_envGrid.velfieldX;
		break;
	case WINDY:
		return m_envGrid.velfieldY;
		break;
	case WINDZ:
		return m_envGrid.velfieldZ;
		break;
	case PGROUND:
		printf("Error, getParamArray() can not return PGROUND, must return float, change return value to template or void to fix\n");
		break;
	default:
		printf("Error, getParamArray() value not supported\n");
		break;
	}
	return nullptr;
}

void environmentGPU::updateOutOfSyncGround()
{
	//First set all data back that was in the ground before
	multiGridKernelLauncherGround(compareAndResetValuesOutGround, 0, m_GHeight, m_dummyGHeight, m_isentropicTemp, m_isentropicVapor,
		m_envGrid.Qv, m_envGrid.Qw, m_envGrid.Qc, m_envGrid.Qr, m_envGrid.Qs, m_envGrid.Qi,
		m_envGrid.potTemp, m_envGrid.velfieldX, m_envGrid.velfieldY, m_envGrid.velfieldZ, m_envGrid.pressure, m_defaultPressure);

	//Then set the groundheight correct
	hipMemcpyAsync(m_GHeight, m_dummyGHeight, m_params.table.totalGroundSize * sizeof(int), hipMemcpyDeviceToDevice, simStream);

	//Update GPU values
	resetGroundValues();

	// We need to wait because we are setting host values based of this execution
	hipStreamSynchronize(simStream);

	hipError_t err = hipGetLastError();
	if (err != hipSuccess) {
		std::cerr << "Cuda error: " << hipGetErrorString(err) << std::endl;
		assert(false);
	}

	m_groundChanged = true;
	m_updateGround = false;
}

void environmentGPU::resetGroundValues()
{
	//Reset values that are in ground
	multiGridKernelLauncherGround(resetValueInGround, 0, m_envGrid.potTemp, m_GHeight);
	multiGridKernelLauncherGround(resetValueInGround, 0, m_envGrid.Qv, m_GHeight);
	multiGridKernelLauncherGround(resetValueInGround, 0, m_envGrid.Qw, m_GHeight);
	multiGridKernelLauncherGround(resetValueInGround, 0, m_envGrid.Qc, m_GHeight);
	multiGridKernelLauncherGround(resetValueInGround, 0, m_envGrid.Qr, m_GHeight);
	multiGridKernelLauncherGround(resetValueInGround, 0, m_envGrid.Qs, m_GHeight);
	multiGridKernelLauncherGround(resetValueInGround, 0, m_envGrid.Qi, m_GHeight);
	multiGridKernelLauncherGround(resetValueInGround, 0, m_envGrid.velfieldX, m_GHeight);
	multiGridKernelLauncherGround(resetValueInGround, 0, m_envGrid.velfieldY, m_GHeight);

	multiGridKernelLauncher(computeNeighbourGPU, 0, m_GHeight, m_neighbourData);
	multiGridKernelLauncherGround(computeIsenTempGroundGPU, 0, m_groundGrid.T, m_isentropicTemp, m_groundGrid.P, m_envGrid.pressure, m_GHeight);
}

void environmentGPU::prepareBrushGPU(parameter paramType, const float brushSize, const glm::ivec3 mousePos, const float brushSmoothnes, const float dt, const float brushIntensity, const float applyValue, const glm::vec3 valueDir, const bool groundErase)
{
	hipMemcpyAsync(m_dummyGHeight, m_GHeight, m_params.table.grid[0].sizeGround * sizeof(float), hipMemcpyDeviceToDevice, simStream);
	bool changedGround = false;
	hipMemsetAsync(m_storBool, 0, sizeof(bool), simStream);

	int blocks = int(std::ceil(brushSize)) - int(std::floor(-brushSize));
	int threads = blocks;

	//Get correct array to possibly change
	float* array = nullptr;
	float* array2 = nullptr;
	float* array3 = nullptr;
	if (paramType == WINDX || paramType == WINDY || paramType == WINDZ)
	{
		array = getParamArray(WINDX);
		array2 = getParamArray(WINDY);
		array3 = getParamArray(WINDZ);
	}
	else if (paramType != PGROUND)
	{
		array = getParamArray(paramType);
	}
	//Actually calculate where to put brush and apply brush values
	float3 valueDirGPU = make_float3(valueDir.x, valueDir.y, valueDir.z);
	int3 mousePosGPU = make_int3(mousePos.x, mousePos.y, mousePos.z);
	applyBrushGPU <<<blocks, threads, 0, simStream >>> (m_params.table, 0, m_GHeight, array, array2, array3, m_dummyGHeight, m_storBool, paramType, brushSize, mousePosGPU, brushSmoothnes, brushIntensity, applyValue, valueDirGPU, groundErase, dt);
	hipStreamSynchronize(simStream);

	if (!m_updatingSimulation)
    {
		// If not simulating, update the renderer ourself
        // TODO, update rendering data
    }

	//Check for ground changed
	hipMemcpyAsync(&changedGround, m_storBool, sizeof(bool), hipMemcpyDeviceToHost, simStream);
	if (changedGround)
	{
		lockGlobal();
		if (!m_updatingSimulation)
		{
			updateOutOfSyncGround();
		}
		else m_updateGround = true; // Notify for next iteration to updateInput ground
		// If done immediately, it could crash the simulation
		unlockGlobal();
	}

	hipError_t err = hipGetLastError();
	if (err != hipSuccess) {
		std::cerr << "Cuda error: " << hipGetErrorString(err) << std::endl;
		assert(false);
	}
}

void environmentGPU::prepareSelectionGPU(parameter paramType, const glm::ivec3 minPos, const glm::ivec3 maxPos, const float applyValue, const glm::vec3 valueDir, const bool groundErase)
{
	hipMemcpyAsync(m_dummyGHeight, m_GHeight, m_params.table.grid[0].sizeGround * sizeof(float), hipMemcpyDeviceToDevice, simStream);
	bool changedGround = false;
	hipMemsetAsync(m_storBool, 0, sizeof(bool), simStream);

	int blocks = maxPos.y - minPos.y + 1;
	int threads = maxPos.x - minPos.x + 1;

	if (blocks <= 0 || threads <= 0)
	{
		printf("Warning: block (%i) or thread (%i) amount are invalid, setting value to 1 \n", blocks, threads);
		blocks = blocks <= 0 ? 1 : blocks;
		threads = threads <= 0 ? 1 : threads;
	}

	//Get correct array to possibly change
	float* array = nullptr;
	float* array2 = nullptr;
	float* array3 = nullptr;
	if (paramType == WINDX || paramType == WINDY || paramType == WINDZ)
	{
		array = getParamArray(WINDX);
		array2 = getParamArray(WINDY);
		array3 = getParamArray(WINDZ);
	}
	else if (paramType != PGROUND)
	{
		array = getParamArray(paramType);
	}
	// Now actually apply the selection to the grid
	float3 valueDirGPU = make_float3(valueDir.x, valueDir.y, valueDir.z);
	int3 minPosGPU = make_int3(minPos.x, minPos.y, minPos.z);
	int3 maxPosGPU = make_int3(maxPos.x, maxPos.y, maxPos.z);
	applySelectionGPU <<<blocks, threads, 0, simStream >>> (m_params.table, 0, m_GHeight, array, array2, array3, m_dummyGHeight, m_storBool, paramType, minPosGPU, maxPosGPU, applyValue, valueDirGPU, groundErase);

	if (!m_updatingSimulation)
    {
		// If not simulating, update the renderer ourself
		// TODO, update rendering data
	}

	//Check for ground changed
	hipMemcpyAsync(&changedGround, m_storBool, sizeof(bool), hipMemcpyDeviceToHost, simStream);
	if (changedGround)
	{
		lockGlobal();
		if (!m_updatingSimulation)
		{
			updateOutOfSyncGround();
		}
		else m_updateGround = true; // Notify for next iteration to updateInput ground
		unlockGlobal();
	}

	hipError_t err = hipGetLastError();
	if (err != hipSuccess) {
		std::cerr << "Cuda error: " << hipGetErrorString(err) << std::endl;
		assert(false);
	}
}

void environmentGPU::resetParameterGPU(parameter paramType)
{

	
	if (paramType == POTTEMP) multiGridKernelLauncher(setToDefault, 0, m_GHeight, m_envGrid.potTemp, m_isentropicTemp);
	if (paramType == WINDX || paramType == WINDY || paramType == WINDZ)
	{
		multiGridKernelLauncher(setToDefault, 0, m_GHeight, m_envGrid.velfieldX, m_defaultVelX);
		multiGridKernelLauncher(setToValue, 0, m_envGrid.velfieldY, 0.0f, false, false);
		multiGridKernelLauncher(setToDefault, 0, m_GHeight, m_envGrid.velfieldZ, m_defaultVelZ);
	}
	if (paramType == PRESSURE) multiGridKernelLauncher(setToDefault, 0, m_GHeight, m_envGrid.pressure, m_defaultPressure); 
	if (paramType == QV) multiGridKernelLauncher(setToDefault, 0, m_GHeight, m_envGrid.Qv, m_isentropicVapor);
	if (paramType == QW) multiGridKernelLauncher(setToValue, 0, m_envGrid.Qw, 0.0f, false, false);
	if (paramType == QC) multiGridKernelLauncher(setToValue, 0, m_envGrid.Qc, 0.0f, false, false);
	if (paramType == QR) multiGridKernelLauncher(setToValue, 0, m_envGrid.Qr, 0.0f, false, false);
	if (paramType == QS) multiGridKernelLauncher(setToValue, 0, m_envGrid.Qs, 0.0f, false, false);
	if (paramType == QI) multiGridKernelLauncher(setToValue, 0, m_envGrid.Qi, 0.0f, false, false);

	if (!m_updatingSimulation)
    {
		// If not simulating, update the renderer ourself
		// TODO, update rendering data
	}
}

void environmentGPU::setHostData(envDebugData& outputCPUData, bool setIsentropics)
{ 
	// Copy over GPU data to our little CPU friend
	// We can just do this due to being async, we are just adding to the queue.
    
    // Set sky values.
    hipMemcpyAsync(outputCPUData.m_envView.potTemp, m_envGrid.potTemp, m_params.table.totalSize * sizeof(float), hipMemcpyDeviceToHost, simStream);
	hipMemcpyAsync(outputCPUData.m_envView.Qv, m_envGrid.Qv, m_params.table.totalSize * sizeof(float), hipMemcpyDeviceToHost, simStream);
	hipMemcpyAsync(outputCPUData.m_envView.Qw, m_envGrid.Qw, m_params.table.totalSize * sizeof(float), hipMemcpyDeviceToHost, simStream);
	hipMemcpyAsync(outputCPUData.m_envView.Qc, m_envGrid.Qc, m_params.table.totalSize * sizeof(float), hipMemcpyDeviceToHost, simStream);
	hipMemcpyAsync(outputCPUData.m_envView.Qr, m_envGrid.Qr, m_params.table.totalSize * sizeof(float), hipMemcpyDeviceToHost, simStream);
	hipMemcpyAsync(outputCPUData.m_envView.Qs, m_envGrid.Qs, m_params.table.totalSize * sizeof(float), hipMemcpyDeviceToHost, simStream);
	hipMemcpyAsync(outputCPUData.m_envView.Qi, m_envGrid.Qi, m_params.table.totalSize * sizeof(float), hipMemcpyDeviceToHost, simStream);
	hipMemcpyAsync(outputCPUData.m_envView.velFieldX, m_envGrid.velfieldX, m_params.table.totalSize * sizeof(float), hipMemcpyDeviceToHost, simStream);
	hipMemcpyAsync(outputCPUData.m_envView.velFieldY, m_envGrid.velfieldY, m_params.table.totalSize * sizeof(float), hipMemcpyDeviceToHost, simStream);
	hipMemcpyAsync(outputCPUData.m_envView.velFieldZ, m_envGrid.velfieldZ, m_params.table.totalSize * sizeof(float), hipMemcpyDeviceToHost, simStream);

    // Set pressure
    hipMemcpyAsync(outputCPUData.m_envView.pressure, m_envGrid.pressure, m_params.table.totalSize * sizeof(float), hipMemcpyDeviceToHost, simStream);

    // Set Ground values
    hipMemcpyAsync(outputCPUData.m_groundView.T, m_groundGrid.T, m_params.table.totalGroundSize * sizeof(float), hipMemcpyDeviceToHost, simStream);
    hipMemcpyAsync(outputCPUData.m_groundView.Qrs, m_groundGrid.Qrs, m_params.table.totalGroundSize * sizeof(float), hipMemcpyDeviceToHost, simStream);
    hipMemcpyAsync(outputCPUData.m_groundView.Qgr, m_groundGrid.Qgr, m_params.table.totalGroundSize * sizeof(float), hipMemcpyDeviceToHost, simStream);
    hipMemcpyAsync(outputCPUData.m_groundView.Qgs, m_groundGrid.Qgs, m_params.table.totalGroundSize * sizeof(float), hipMemcpyDeviceToHost, simStream);
    hipMemcpyAsync(outputCPUData.m_groundView.Qgi, m_groundGrid.Qgi, m_params.table.totalGroundSize * sizeof(float), hipMemcpyDeviceToHost, simStream);
    hipMemcpyAsync(outputCPUData.m_groundView.P, m_groundGrid.P, m_params.table.totalGroundSize * sizeof(float), hipMemcpyDeviceToHost, simStream);
    hipMemcpyAsync(outputCPUData.m_groundView.t, m_groundGrid.t, m_params.table.totalGroundSize * sizeof(float), hipMemcpyDeviceToHost, simStream);
    hipMemcpyAsync(outputCPUData.m_groundHeight, m_GHeight, m_params.table.totalGroundSize * sizeof(int), hipMemcpyDeviceToHost, simStream);


	if (setIsentropics)
    {
        hipMemcpyAsync(outputCPUData.m_envTemp, m_isentropicTemp, m_params.table.totalYSize* sizeof(float), hipMemcpyDeviceToHost, simStream);
        hipMemcpyAsync(outputCPUData.m_envVapor, m_isentropicVapor, m_params.table.totalYSize* sizeof(float), hipMemcpyDeviceToHost, simStream); 
        hipMemcpyAsync(outputCPUData.m_envPressure, m_defaultPressure, m_params.table.totalYSize* sizeof(float), hipMemcpyDeviceToHost, simStream); 
    }


	hipError_t err = hipGetLastError();
	if (err != hipSuccess)
	{
	    std::cerr << "error: " << hipGetErrorString(err) << std::endl;
	    assert(false);
	}
}

void environmentGPU::setHostSettingsData(float& time, int day, float sunStrength, float longitude, bool pauseDiurnal) 
{
	// If time < 0, we have not updated it in editor, so we retrieve from environmnemt
    if (time < 0) time = m_time;
    else m_time = time;

	m_day = day;
    m_sunStrength = sunStrength;
    m_longitude = longitude;
    m_pauseDiurnal = pauseDiurnal;
}

void environmentGPU::setMicroPhysDataValues(glm::ivec3 minPos, glm::ivec3 maxPos, bool active)
{
	m_microPhysMinPos = minPos;
    m_microPhysMaxPos = maxPos;
	m_microPhysDataActive = active;
}

void environmentGPU::retrieveMicroPhysResults(microPhysEnvValuesSingle& singleParamsCPU)
{
	// Compile-time check to see if it is legal to copy
	static_assert(std::is_trivially_copyable_v<microPhysicsParams>);
	static_assert(std::is_standard_layout_v<microPhysicsParams>);
	static_assert(sizeof(microPhysicsParams) == sizeof(microPhysEnvValuesSingle), "Struct microPhysicsParams and struct microPhysEnvValuesSingle are not the same");
	static_assert(offsetof(microPhysicsParams, PVSUB) == offsetof(microPhysEnvValuesSingle, PVSUB), "Struct microPhysicsParams and struct microPhysEnvValuesSingle have different offsets");

	// Copy GPU to CPU data
	hipMemcpyAsync(&singleParamsCPU, m_microPhysRes, sizeof(microPhysicsParams), hipMemcpyDeviceToHost, simStream);
}

void environmentGPU::getDebugArrayValues(envDebugData& outputCPUData) 
{
    if (m_debugArray0) hipMemcpyAsync(outputCPUData.m_debugArray0, m_debugArray0, m_params.table.totalSize * sizeof(float), hipMemcpyDeviceToHost, simStream);
    if (m_debugArray1) hipMemcpyAsync(outputCPUData.m_debugArray1, m_debugArray1, m_params.table.totalSize * sizeof(float), hipMemcpyDeviceToHost, simStream);
    if (m_debugArray2) hipMemcpyAsync(outputCPUData.m_debugArray2, m_debugArray2, m_params.table.totalSize * sizeof(float), hipMemcpyDeviceToHost, simStream);
}

void environmentGPU::synchronizeSimStream()
{
	hipStreamSynchronize(simStream);
}

template<typename Kernel, typename ...Args>
void environmentGPU::multiGridKernelLauncher(Kernel kernel, unsigned int countSharedBytes, Args ... arguments)
{
	for (int i = 0; i < m_params.table.grids; i++)
	{
		dim3 gridDim = dim3(m_params.dataLaunch[i].gridDimX, m_params.dataLaunch[i].gridDimY, m_params.dataLaunch[i].gridDimZ);
		dim3 blockDim = dim3(m_params.dataLaunch[i].blockDimX, m_params.dataLaunch[i].blockDimY, m_params.dataLaunch[i].blockDimZ);
		unsigned int sharedDataSize = countSharedBytes * (blockDim.x + 2) * (blockDim.y + 2) * sizeof(float);
		kernel <<<gridDim, blockDim, sharedDataSize, simStream >>> (m_params.table, i, arguments...);
	}
}

template<typename Kernel, typename ...Args>
void environmentGPU::multiGridKernelLauncherGround(Kernel kernel, unsigned int countSharedBytes, Args ... arguments)
{
	for (int i = 0; i < m_params.table.grids; i++)
	{
		dim3 gridDim = dim3(m_params.dataLaunchGround[i].gridDimX, m_params.dataLaunchGround[i].gridDimY, m_params.dataLaunchGround[i].gridDimZ);
		dim3 blockDim = dim3(m_params.dataLaunchGround[i].blockDimX, m_params.dataLaunchGround[i].blockDimY, m_params.dataLaunchGround[i].blockDimZ);
		unsigned int sharedDataSize = countSharedBytes * (blockDim.x + 2) * (blockDim.z + 2) * sizeof(float);
		kernel <<<gridDim, blockDim, sharedDataSize, simStream >>> (m_params.table, i, arguments...);
	}
}

template<typename Kernel, typename ...Args>
void environmentGPU::multiGridKernelLauncherY(Kernel kernel, unsigned int sharedBytes, Args ... arguments)
{
	for (int i = 0; i < m_params.table.grids; i++)
	{
		// For y, we just check if our y axis of this grid is larger than our max blockDim, if it is, add more blocks
		dim3 blockDim = dim3(1, 256, 1);
		int blocksNeeded = int(std::ceilf(float(m_params.table.grid[i].sizeY) / float(blockDim.y)));
		dim3 gridDim = dim3(1, blocksNeeded, 1);
		kernel <<<gridDim, blockDim, sharedBytes, simStream >>> (m_params.table, i, arguments...);
	}
}

template<typename Kernel, typename ...Args>
void environmentGPU::multiGridKernelLauncherNoHalo(Kernel kernel, unsigned int countSharedBytes, Args ... arguments)
{
	for (int i = 0; i < m_params.table.grids; i++)
	{
		dim3 gridDim = dim3(m_params.dataLaunch[i].gridDimX, m_params.dataLaunch[i].gridDimY, m_params.dataLaunch[i].gridDimZ);
		dim3 blockDim = dim3(m_params.dataLaunch[i].blockDimX, m_params.dataLaunch[i].blockDimY, m_params.dataLaunch[i].blockDimZ);
		unsigned int sharedDataSize = countSharedBytes * blockDim.x * blockDim.y * sizeof(float);
		kernel << <gridDim, blockDim, sharedDataSize, simStream >> > (m_params.table, i, arguments...);
	}
}
