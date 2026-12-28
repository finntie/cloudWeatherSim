#include "simulating/kernelSky.cuh"

#include "math/meteoformulas.cuh"
#include "math/cudaMath.cuh"

// Shared
#include "meteoconstants.hpp"
#include "utils.cuh"

#include "msvc_defines.h"
#include <hip/hip_runtime.h>

__constant__ float gammaR;
__constant__ float gammaS;
__constant__ float gammaI;

__constant__ float simSpeed{ 1.0f };
__constant__ float simDeltaTime{ 0.0f };

// Forward declare device kernels

__device__ float advectPPMFlux(float voxelSize, const float velocity, const float valL, const float valC, const float valR, const float dt);

__device__ bool setGround(const gridData& p, const int* GHeight, int* groundHeight, const int x, const int y, const int z, const bool ground);

__forceinline__ __device__ bool isGroundGPU(const gridData& p, const int* GHeight, const int x, const int y, const int z);

// Get child values
__device__ float getChildValue(const gridData& child, const float* array, const Neigh* neigh, int x, int y, int z);
__device__ float4 getChildValue(const gridData& child, const float4* array, const Neigh* neigh, int x, int y, int z);
__device__ float getChildValueGround(const gridData& child, const float* array, int x, int z);
__device__ float getChildValueGroundInt(const gridData& child, const int* array, int x, int z);
__device__ float getChildValueWind(const gridData& child, const float* array, const Neigh* neigh, int x, int y, int z, direction dir); // Use direction, EX: LEFT = VelX, grabbing the child to the left (-X)

// Get avarage velocity at index due to use of MAC grid, direction telling if we want X, Y or Z velocity
__device__ float getVelAtIdx(const gridTable& p, int level, const Neigh neigh, const boundsEnv& boundaryCondition, direction XYZ, const float* velocityField, const float customData, const int idx, const int x, const int y, const int z);
__device__ __forceinline__ void fillSharedNeigh(const gridTable& p, int level, const Neigh& neigh, const Neigh* neighFull, float* sharedData, const float* data, const float customData, const int& idx, const int& x, const int& y, const int& z, const boundsEnv& boundaryConditions, const direction windDir = NONE);
__device__ __forceinline__ void fillSharedNeighGround(const gridTable& p, int level, float* sharedData, const float* data, const float customData, const int& idx, const int& x, const int& z, const boundCon& boundaryConditionOutside);
__device__ __forceinline__ float fillNeighbourData(const bool neighbourOutside, const envType type, const boundsEnv& boundaryConditions, const float* data, const int idx, const int offset, const int maxGridSize, const float customData, bool up = false);
__device__ __forceinline__ void fillDataBoundCon(boundCon condition, float& output, const float data, const float customData);
__device__ __forceinline__ float fillDataBoundConRet(boundCon condition, const float data, const float customData);
__device__ __forceinline__ float getValueExtraDirShared(const gridTable& p, const int level, const Neigh* neigh, const float* data, const float* sharedData, const int idx, const int idxShared, const int offset, const int offsetShared, direction dir, direction windDir);
__device__ __forceinline__ float getValueExtraForwardBackward(const gridTable& p, const int level, const Neigh* neigh, const boundsEnv& boundaryConditions, const float* data, const float customData, int idx, const int x, const int y, const int z, direction windDir, bool forward = true);



void initKernelSky(void* stream)
{
	const float b = 0.8f;
	const float d = 0.25f;
	float GammaR = tgammaf(4.0f + b);
	float GammaS = tgammaf(4.0f + d);
	float GammaI = GammaS;
	hipMemcpyToSymbolAsync(HIP_SYMBOL(gammaR), &GammaR, sizeof(float), 0, hipMemcpyHostToDevice, static_cast<hipStream_t>(stream));
	hipMemcpyToSymbolAsync(HIP_SYMBOL(gammaS), &GammaS, sizeof(float), 0, hipMemcpyHostToDevice, static_cast<hipStream_t>(stream));
	hipMemcpyToSymbolAsync(HIP_SYMBOL(gammaI), &GammaI, sizeof(float), 0, hipMemcpyHostToDevice, static_cast<hipStream_t>(stream));
}

void setConstantsKernelSky(float _simSpeed, float _simDt, void* stream)
{
	hipMemcpyToSymbolAsync(HIP_SYMBOL(simSpeed), &_simSpeed, sizeof(float), 0, hipMemcpyHostToDevice, static_cast<hipStream_t>(stream));
	hipMemcpyToSymbolAsync(HIP_SYMBOL(simDeltaTime), &_simDt, sizeof(float), 0, hipMemcpyHostToDevice, static_cast<hipStream_t>(stream));
	hipError_t err = hipGetLastError();
	if (err != hipSuccess) {
		std::cerr << "error3: " << hipGetErrorString(err) << std::endl;
		assert(false);
	}
}

//-------------------------------------DIFFUSION-------------------------------------


__global__ void diffuseRedBlack(gridTable p, int level, const float* groundT, const float* pressuresAir, const float* groundP, const float* defaultVal,
	const float* input, float* output, const float* dt, const int type, boundsEnv bounds, bool red, Neigh* neigh)
{
	// Kernel data
	extern __shared__ float sharedBlock[]; // Dynamic shared data
	const int sharedBlockWidth = blockDim.x + 2;
	int idxsData = threadIdx.x + 1 + (threadIdx.y + 1) * sharedBlockWidth;

	const gridData& grid = p.grid[level];
	const bool gotChild = hasChild(p, level);
	const gridData& child = gotChild ? p.grid[level + 1] : grid;
	const int gSize = grid.resDecrease == 1 ? 0 : grid.resDecrease; // Ghost cell size
	
	int x = threadIdx.x + blockDim.x * blockIdx.x + gSize;
	int y = threadIdx.y + blockDim.y * blockIdx.y;
	int z = int(float(blockIdx.z) * grid.invBlockSpreadDepth) + gSize; // Get z index from spread and block index on z dimension.
	int curZ = z;
	// Accurate normal value = 0.005 *
	const float k = 0.05f * *dt / (grid.voxelSize * grid.voxelSize);  // Viscosity value

	bool valid = true;
	bool inside = true;
	if (x >= grid.sizeX - gSize || y >= grid.sizeY || z >= grid.sizeZ - gSize) inside = false;// Avoid outside access
	int idx = inside ? grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset : grid.idxOffset;
	if (idx < grid.idxOffset)
	{
		idx = grid.idxOffset; valid = false;
	}
	if (idx > p.totalSize)
	{
		printf("grid: %i x %i, y %i, z%i, idx %i, offset %i, maxSize %i", level, x, y, z, idx, grid.idxOffset, p.totalSize);
	}

	direction windDir = type == 2 ? RIGHT : (type == 3 ? UP : (type == 4 ? FORWARD : NONE));
	Neigh curNeigh = neigh[idx];
	float curValue = input[idx];

	// Make sure to not access nullptr
	float defaultValue = defaultVal && inside ? defaultVal[y + grid.idxOffsetY] : 0.0f;

	// Already set forward and current to the position where they can get easily swapped in the for loop
	float forward = 0.0f;	
	float current = 0.0f;	
	float backward = 0.0f;

	// Only start filling if current idx is valid and inside
	if (valid && inside)
	{
		if (Neigh::has(curNeigh.getTypeCurrent(), GROUND)) fillDataBoundCon(bounds.ground, forward, curValue, defaultValue);// Fill forward if at ground
		else forward = curValue;
		if (gotChild && Neigh::has(curNeigh.getTypeBackward(), CHILD)) current = windDir == NONE ? getChildValue(child, input, neigh, x, y, z - 1) : getChildValueWind(child, input, neigh, x, y, z - 1, windDir);
		else current = fillNeighbourData(curNeigh.getOutsideBackward(), curNeigh.getTypeBackward(), bounds, input, idx, getAdjustedOffsetZ(p, level, x, y, z, idx, true), p.totalSize, defaultValue);
		//if (gotChild) printf("level: %i offset: %i, idx %i, valid: %i, %i, %i, %i, current/Backward: %f, outsdieBack %i, typeBack %i, dataOffset[%i + %i]: %f\n", level, grid.idxOffset, idx, int(valid), x, y, z, current, curNeigh.getOutsideBackward(), curNeigh.getTypeBackward(), idx, getAdjustedOffsetZ(p, level, x, y, z, -1, true), input[idx + getAdjustedOffsetZ(p, level, x, y, z, -1, true)]);
	}

	// We just grab the Z for the next block index and loop until there
	for (; z < fminf(grid.sizeZ - gSize, ceilf(float(blockIdx.z + 1) * grid.invBlockSpreadDepth)) + gSize; z++)
	{
		bool prevValid = valid;

		// If z changed, we looped at least once, so we need to recalculate the values
		if (curZ != z)
		{
			// Early birds can wait
			__syncthreads();

			if (inside) idx = grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset;
			// if idx is invalid, we are inside a child
			if (idx < grid.idxOffset)
			{
				idx = grid.idxOffset;
				valid = false;
			}
			else valid = true;

			curNeigh = neigh[idx];
			curValue = input[idx];
			curZ = z;
		}

		// If previous was a child, but current is correct, we still have to fill all data
		if (!prevValid && valid && inside)
		{
			if (Neigh::has(curNeigh.getTypeCurrent(), GROUND)) fillDataBoundCon(bounds.ground, current, curValue, defaultValue);
			else current = curValue;
			if (inside && gotChild && Neigh::has(curNeigh.getTypeBackward(), CHILD)) backward = windDir == NONE ? getChildValue(child, input, neigh, x, y, z - 1) : getChildValueWind(child, input, neigh, x, y, z - 1, windDir);
			else current = fillNeighbourData(curNeigh.getOutsideBackward(), curNeigh.getTypeBackward(), bounds, input, idx, getAdjustedOffsetZ(p, level, x, y, z, idx, true), p.totalSize, defaultValue);
		}
		else
		{
			backward = current;
			current = forward;
		}
		if (inside && valid && gotChild && Neigh::has(curNeigh.getTypeForward(), CHILD)) forward = windDir == NONE ? getChildValue(child, input, neigh, x, y, z + 1) : getChildValueWind(child, input, neigh, x, y, z + 1, windDir);
		else if (inside && valid) forward = fillNeighbourData(curNeigh.getOutsideForward(), curNeigh.getTypeForward(), bounds, input, idx, getAdjustedOffsetZ(p, level, x, y, z, idx), p.totalSize, defaultValue);

		if (valid && inside) fillSharedNeigh(p, level, curNeigh, neigh, sharedBlock, input, defaultValue, idx, x, y, z, bounds, windDir);

		__syncthreads();

		// We do not return, since we still need to fill data
		if (!valid || !inside || (x + y + z) % 2 == static_cast<int>(red) || Neigh::has(curNeigh.getTypeCurrent(), GROUND)) continue;
		
		///if (level == 1 && sharedBlock[idxsData] == 0.0f && y == 1 && x == 7) printf("x %i y %i z %i, sharedWritten[%i]: %f data[%i] = %f, customData: %f \n", x, y, z, idxsData, sharedBlock[idxsData], idx, input[idx], defaultValue);


		//if (x == 5 && z == 5 && y == 5) printf("x %i y %i z %i, backward %f, current %f, current2 %f, forward %f, OutsideFor %i, isSkyFor %i, AdjustedOffsetFor %i\n", x, y, z, backward, current, curValue, forward, int(curNeigh.getOutsideForward()), int(curNeigh.getTypeForward() == SKY), getAdjustedOffsetZ(p, level, x, y, z, idx));


		//float l = 0.0f, r = 0.0f, d = 0.0f, u = 0.0f, f = 0.0f, b = 0.0f;
		float sumDirs = 0.0f;

		// We use custom boundary conditions on ground for temperature,
		// This is because we do not save potential temp on the ground
		if (type == 0)
		{
			// We already checked if idx was inside child, so this should be fine
			const int idxG = grid.indicesGround[x + z * grid.sizeX] + grid.idxOffsetGround;
			const int idxGL = x > 0 ? idxG - 1 : idxG;
			const int idxGR = x + 1 < grid.sizeX ? idxG + 1 : idxG;
			const int idxGF = z + 1 < grid.sizeZ ? idxG + getAdjustedOffsetGroundZ(p, level, x, z, idxG) : idxG;
			const int idxGB = z > 0 ? idxG + getAdjustedOffsetGroundZ(p, level, x, z, idxG, true) : idxG;

			bool inC = gotChild && isInChild(child, x - 1, z); // We need to check if the value is in a child
			const float potTempl = MForms::potentialTemp((inC ? getChildValueGround(child, groundT, x - 1, z) : groundT[idxGL]) - 273.15f, pressuresAir[idx], inC ? getChildValueGround(child, groundP, x - 1, z) : groundP[idxGL]) + 273.15f;
			inC = gotChild && isInChild(child, x + 1, z);
			const float potTempr = MForms::potentialTemp((inC ? getChildValueGround(child, groundT, x + 1, z) : groundT[idxGR]) - 273.15f, pressuresAir[idx], inC ? getChildValueGround(child, groundP, x + 1, z) : groundP[idxGR]) + 273.15f;
			const float potTempd = MForms::potentialTemp(groundT[idxG] - 273.15f, pressuresAir[idx], groundP[idxG]) + 273.15f;
			inC = gotChild && isInChild(child, x, z + 1);
			const float potTempf = MForms::potentialTemp((inC ? getChildValueGround(child, groundT, x, z + 1) : groundT[idxGF]) - 273.15f, pressuresAir[idx], inC ? getChildValueGround(child, groundP, x, z + 1) : groundP[idxGF]) + 273.15f;
			inC = gotChild && isInChild(child, x, z - 1);
			const float potTempb = MForms::potentialTemp((inC ? getChildValueGround(child, groundT, x, z - 1) : groundT[idxGB]) - 273.15f, pressuresAir[idx], inC ? getChildValueGround(child, groundP, x, z - 1) : groundP[idxGB]) + 273.15f;

			const float sharedl = sharedBlock[idxsData - 1];
			const float sharedr = sharedBlock[idxsData + 1];
			const float sharedd = sharedBlock[idxsData - sharedBlockWidth];
			const float sharedu = sharedBlock[idxsData + sharedBlockWidth];

			//if (level == 1 && sharedl == 0.0f) printf("x %i, y %i, z %i, current %f, leftshared %f, actualLeft %f, idx %i\n", x, y, z, sharedBlock[idxsData], sharedl, input[idx - 1], idx);

			const bool lIsGround = Neigh::has(curNeigh.getTypeLeft(), GROUND);
			const bool rIsGround = Neigh::has(curNeigh.getTypeRight(), GROUND);
			const bool uIsGround = Neigh::has(curNeigh.getTypeUp(), GROUND);
			const bool dIsGround = Neigh::has(curNeigh.getTypeDown(), GROUND);
			const bool fIsGround = Neigh::has(curNeigh.getTypeForward(), GROUND);
			const bool bIsGround = Neigh::has(curNeigh.getTypeBackward(), GROUND);

			sumDirs += sharedu; // No ground upwards, so we can just use the shared block
			sumDirs += lIsGround && dIsGround ? potTempl : sharedl;
			sumDirs += rIsGround && dIsGround ? potTempr : sharedr;
			sumDirs += (dIsGround) ? potTempd : sharedd;
			sumDirs += fIsGround && dIsGround ? potTempf : forward;
			sumDirs += bIsGround && dIsGround ? potTempb : backward;


			//if (x == 5 && z == 5 && y == 1) printf("x %i y %i z %i, isGround; %i, valueIfGround: %f, normalValue %f \n", x, y, z, int(dIsGround), potTempd, sharedd);
			//if (x == 9 && z == 9 && y == 9) printf("x %i y %i z %i, valueUp %f \n", x, y, z, sharedu);
			//if (level == 1 && x == 4 && y == 1 && z == 10) printf("level: %i, x %i y %i z %i, Up %f, Left %f, Right %f, Down %f, For %f, Back %f, Cur %f, sumDirs: %f, typeLeft: %i and right %i, Idx: %i, offsetLeft: %i, valueThere: %f\n", level, x, y, z, sharedu, sharedl, sharedr, sharedd, forward, backward, curValue, sumDirs, curNeigh.getTypeLeft(), curNeigh.getTypeRight(), idx, -getAdjustedOffsetX(p, level, z), input[idx -getAdjustedOffsetX(p, level, z)]);

		}
		else
		{
			sumDirs += sharedBlock[idxsData - 1];
			sumDirs += sharedBlock[idxsData + 1];
			sumDirs += sharedBlock[idxsData - sharedBlockWidth];
			sumDirs += sharedBlock[idxsData + sharedBlockWidth];
			sumDirs += forward;
			sumDirs += backward;
		}

		output[idx] = (curValue + k * (sumDirs)) / (1 + 6 * k);
	}
}

//-------------------------------------ADVECTION-------------------------------------


__global__ void advectGroundWaterGPU(const gridTable p, int level, const int* GHeight, float* Qrs, float* Qgr)
{
	extern __shared__ float sharedBlock[];
	float* sharedBlockQrs = (float*)sharedBlock;
	float* sharedBlockQgr = (float*)&sharedBlock[(blockDim.x + 2) * (blockDim.y + 2)]; // Offset array
	const int sharedBlockWidth = blockDim.x + 2;
	int idxsData = threadIdx.x + 1 + (threadIdx.z + 1) * sharedBlockWidth;


	const gridData& grid = p.grid[level];
	const int gSize = grid.resDecrease == 1 ? 0 : grid.resDecrease;
	const bool gotChild = hasChild(p, level);
	const gridData& child = gotChild ? p.grid[level + 1] : grid;
	int x = threadIdx.x + blockDim.x * blockIdx.x + gSize;
	int z = threadIdx.z + blockDim.z * blockIdx.z + gSize;

	bool valid = true;
	bool inside = true;
	if (x >= grid.sizeX - gSize|| z >= grid.sizeZ - gSize) // Avoid outside access
	{
		inside = false;
	}


	for (; z < fminf(grid.sizeZ - gSize, ceilf(float(blockIdx.z + 1) * grid.invBlockSpreadDepth)) + gSize; z++)
	{
		int idx = grid.indicesGround[x + z * grid.sizeX] + grid.idxOffsetGround;
		if (idx < grid.idxOffsetGround)
		{
			idx = grid.idxOffset;
			valid = false;
		}

		// Filling shared data, the moisture in the ground uses NEUMANN
		if (inside) fillSharedNeighGround(p, level, sharedBlockQgr, Qgr, 0.0f, idx, x, z, DIRICHLET);
		if (inside) fillSharedNeighGround(p, level, sharedBlockQrs, Qrs, 0.0f, idx, x, z, NEUMANN);

		__syncthreads();

		if (!inside || !valid) continue;

		int GHeightC = GHeight[idx];
		int GHeightL = (gotChild && isInChild(child, x - 1, z)) ? getChildValueGroundInt(child, GHeight, x - 1, z) : GHeight[idx - 1];
		int GHeightR = (gotChild && isInChild(child, x + 1, z)) ? getChildValueGroundInt(child, GHeight, x + 1, z) : GHeight[idx + 1];
		int GHeightB = (gotChild && isInChild(child, x, z - 1)) ? getChildValueGroundInt(child, GHeight, x, z - 1) : GHeight[idx - getAdjustedOffsetGroundZ(p, level, x, z, idx, true)];
		int GHeightF = (gotChild && isInChild(child, x, z + 1)) ? getChildValueGroundInt(child, GHeight, x, z + 1) : GHeight[idx + getAdjustedOffsetGroundZ(p, level, x, z, idx, false)];

		// Set neighbour values
		const float rsC = sharedBlockQrs[idxsData];
		const float rsL = sharedBlockQrs[idxsData - 1];
		const float rsR = sharedBlockQrs[idxsData + 1];
		const float rsB = sharedBlockQrs[idxsData - sharedBlockWidth];
		const float rsF = sharedBlockQrs[idxsData + sharedBlockWidth];

		const float grC = sharedBlockQgr[idxsData];
		const float grL = sharedBlockQgr[idxsData - 1];
		const float grR = sharedBlockQgr[idxsData + 1];
		const float grB = sharedBlockQgr[idxsData - sharedBlockWidth];
		const float grF = sharedBlockQgr[idxsData + sharedBlockWidth];

		// Using helper Lambda function to calculate flow to cell from each direction
		// 'To' meaning the current cell and 'From' meaning the neighbouring
		auto flowSlope = [&](float heightFrom, float heightTo, float grFrom, float grTo, float rsFrom, float rsTo, float& outputGr, float& outputRs)
			{
				// Using Manning Formula: V = 1 / n * Rh^2/3 * S^1/2
				// We use for n = 0.030.
				// RH is weird for open way, so we use water depth, which is in our case is Qgr * 1 (in meters)
				const float n = 1 / 0.03f;

				// Hydraulic conductivity of the ground in m/s (How easy water flows through ground) https://structx.com/Soil_Properties_007.html
				const float k{ 5e-5f }; //Sand	

				// Divide by 1.0f is useless but its to say that height changed with n by 1 meters.
				const float slope = heightFrom - heightTo / 1.0f;

				const bool fromPrev = slope > 0.0f;
				const float slopeFromRain = fromPrev ? grFrom : grTo;
				const float slopeFromWater = fromPrev ? rsFrom : rsTo;

				float changeRain = 0.0f;

				if (slopeFromRain != 0.0f)
				{
					// Height of water
					const float RH = slopeFromRain;
					const float speed = n * powf(RH, 2.0f / 3.0f);

					// In m/s
					const float vel = speed * pow(slope, 0.5f);

					// Speed * time = distance, time will be included after limiting
					// Multiplying by slopeFromRain makes the water kind of stick the less it is, which is okay
					changeRain = vel * slopeFromRain;
				}
				const float changeWater = Constants::g * k * slopeFromWater * slope;

				// Now diffusion
				const float DG = 1.75e-3f; // diffusion coefficient for ground rain water https://dtrx.de/od/diff/
				const float DS = 1.8e-5f; // diffusion coefficient for subsurface water https://www.researchgate.net/figure/Diffusion-coefficient-for-water-in-soils_tbl2_267235072

				const float diffusionR = 1 / (grid.voxelSize * grid.voxelSize) * DG;
				const float diffusionW = 1 / (grid.voxelSize * grid.voxelSize) * DS;

				const float lapR = (grFrom - grTo) * diffusionR;
				const float lapSR = (rsFrom - rsTo) * diffusionW;

				const bool fromPrevR = lapR > 0.0f;
				const bool fromPrevSR = lapSR > 0.0f;

				//Limit both outcomes, using abs to use the fmin correctly.
				const float flowGroundRain = simDeltaTime * fmin(fabsf(lapR) * simSpeed, fromPrevR ? grFrom : grTo) * (lapR > 0.0f ? 1.0f : -1.0f);
				const float flowGroundWater = simDeltaTime * fmin(fabsf(lapSR) * simSpeed, fromPrevSR ? rsFrom : rsTo) * (lapSR > 0.0f ? 1.0f : -1.0f);

				const float slopeFlowRain = simDeltaTime * fmin(fabsf(changeRain) * simSpeed, fromPrev ? grFrom : grTo) * (changeRain > 0.0f ? 1.0f : -1.0f);
				const float slopeFlowWater = simDeltaTime * fmin(fabsf(changeWater) * simSpeed, fromPrev ? rsFrom : rsTo) * (changeWater > 0.0f ? 1.0f : -1.0f);

				outputGr += flowGroundRain + slopeFlowRain;
				outputRs += flowGroundWater + slopeFlowWater;
			};

		// Go over all directions and add them
		float finalGr = grC, finalRs = rsC;
		flowSlope(float(GHeightL), float(GHeightC), grL, grC, rsL, rsC, finalGr, finalRs);
		flowSlope(float(GHeightR), float(GHeightC), grR, grC, rsR, rsC, finalGr, finalRs);
		flowSlope(float(GHeightB), float(GHeightC), grB, grC, rsB, rsC, finalGr, finalRs);
		flowSlope(float(GHeightF), float(GHeightC), grF, grC, rsF, rsC, finalGr, finalRs);

		Qgr[idx] = finalGr;
		Qrs[idx] = finalRs;
	}
	//if (Qgr[idx] < 0.0f) printf("x %i, z %i, Qgr[idx] %e, grL %e, grC %e, grB %e\n", x, z, Qgr[idx], grL, grC, grB);
}

__device__ float advectPPMFlux(float voxelSize, const float velocity, const float valL, const float valC, const float valR, const float dt)
{
	const float veli = velocity;

	//Calculate C (Courant number)
	float C = veli * dt / voxelSize;
	//if (fabsf(C) > 1.0f) printf("HOW IS THIS HIGHER THAN 1.0??, %f %f, %f\n", veli, dt, C);
	//We limit, this is not good, but we already do substeps, so just in case to not get an error:
	C = C > 1.0f ? 1.0f : (C < -1.0f ? -1.0f : C);

	const float qMin = fminf(valL, fminf(valC, valR));
	const float qMax = fmaxf(valL, fmaxf(valC, valR));

	//Slope limiter: van Leer
	float s = 0.0f;
	const float diffLeft = valC - valL;
	const float diffRight = valR - valC;

	//Check if qi is NOT a local extremum (higher or lower then both neighbours)
	//Meaning, if (1,2,3), this would be true. In the case (1,2,1), it would be false.
	if (diffLeft * diffRight > 0.0f)
	{
		//This we do to make sure the slope does not overshoot left or right.
		//       
		//    Overshoot  
		//        /-\______
		//       /
		//      /
		//---\_/
		//  Undershoot
		//     
		const float diffBoth = valR - valL;
		const float absLeft = fabsf(diffLeft);
		const float absRight = fabsf(diffRight);
		const float absBoth = fabsf(diffBoth);

		const float minDiff = fminf(absRight, absLeft);
		const float slopeLimit = fminf(0.5f * absBoth, minDiff);

		//Sign
		s = diffBoth >= 0.0f ? slopeLimit : -slopeLimit;
	}

	//Set initial parabolic edges
	const float qLS = valC - 0.5f * s; //Left edge
	const float qRS = valC + 0.5f * s; //Right edge

	//Monotonicity constrained from Walcek
	float B = 1.0f;

	//If right edge is bigger then max or left edge is smaller then minimum.
	//Can only happen if qi is NOT a local extremum (s = 0.0)
	if (qRS > qMax)
	{
		const float denominator = qRS - valC;
		if (denominator > 1e-16f)
		{
			B = fminf(B, (qMax - valC) / denominator);
		}
	}
	if (qLS < qMin)
	{
		const float denominator = valC - qLS;
		if (denominator > 1e-16f)
		{
			B = fminf(B, (valC - qMin) / denominator);
		}
	}

	//Scale to be in between min and max
	float qR = valC + B * (qRS - valC);
	float qL = valC + B * (qLS - valC);

	//Fix extremum (qi is higher/lower then neighbours) i.e. (1,2,1)
	//We just flatten it...
	if ((qR - valC) * (valC - qL) <= 0.0f)
	{
		qR = qL = valC;
	}


	float flux = 0.0f;
	if (C > 0.0f)
	{
		//a + bx + cx^2 (C being the variable (x))
		const float qq = qR + C * (-qL - 2 * qR + 3 * valC) + C * C * (qL + qR - 2 * valC);
		flux = veli * qq;
	}
	else
	{
		//a + bx + cx^2 (C being the variable (x))
		const float qq = qR + C * (-2 * qL - qR + 3 * valC) + C * C * (qL + qR - 2 * valC);
		flux = veli * qq;
	}

	return flux;
}

__global__ void advectPPMX(const gridTable p, int level, 
	const float* __restrict__ arrayIn,
	float* __restrict__ arrayOut,
	const float* __restrict__ defaultVal,
	const float* __restrict__ velfieldX,
	const float* __restrict__ defVelX,
	const Neigh* __restrict__  neigh,
	const int* __restrict__ GHeight,
	const boundsEnv bounds,
	const float* dt,
	const direction windDir)
{
	// One shared for values
	extern __shared__ float sharedBlock[]; // Dynamic shared data
	const int sharedBlockWidth = blockDim.x + 2;
	int idxsData = threadIdx.x + 1 + (threadIdx.y + 1) * sharedBlockWidth;

	const gridData& grid = p.grid[level];
	const int gSize = grid.resDecrease == 1 ? 0 : grid.resDecrease;
	const bool gotChild = hasChild(p, level);
	const gridData& child = gotChild ? p.grid[level + 1] : grid;

	int x = threadIdx.x + blockDim.x * blockIdx.x + gSize;
	int y = threadIdx.y + blockDim.y * blockIdx.y;
	int z = int(ceilf(float(blockIdx.z) * grid.invBlockSpreadDepth)) + gSize; // Get z index from spread and block index on z dimension.
	int idx = grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset;
	int curZ = z;

	bool valid = true;
	bool inside = true;
	if (x >= grid.sizeX - gSize || y >= grid.sizeY || z >= grid.sizeZ - gSize) inside = false;
	else if (idx < grid.idxOffset) valid = false;

	if (!valid || !inside) idx = grid.idxOffset;

	// We just grab the Z for the next block index and loop until there
	for (; z < fminf(grid.sizeZ - gSize, ceilf(float(blockIdx.z + 1) * grid.invBlockSpreadDepth)) + gSize; z++)
	{
		if (curZ != z)
		{
			// Early birds can wait
			__syncthreads();
			if (inside) idx = grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset;
			if (idx < grid.idxOffset) valid = false, idx = grid.idxOffset;
			else valid = true;
			curZ = z;
		}
		Neigh curNeigh = neigh[idx];
		float curVel = velfieldX[idx];

		if (valid && inside) fillSharedNeigh(p, level, curNeigh, neigh, sharedBlock, arrayIn, (defaultVal ? defaultVal[y = grid.idxOffsetY] : 0.0f), idx, x, y, z, bounds, windDir);
		__syncthreads();

		// We do not return, we just continue and wait for the rest of the threads. 
		if (!valid || !inside || isGroundGPU(grid, GHeight, x, y, z)) continue;

		// Downwind is when velocity is coming from the back
		// And since we are currently looking forward, downwind is moving with use thus positive
		bool downWind = curVel >= 0.0f;

		float extraRight = 0.0f;
		// If not downwind, we need to use extra Right
		if (!downWind)
		{
			extraRight = getValueExtraDirShared(p, level, neigh, arrayIn, sharedBlock, idx, idxsData, 1, 1, RIGHT, windDir);
		}

		float valL = downWind ? sharedBlock[idxsData - 1] : extraRight;
		float valR = downWind ? sharedBlock[idxsData + 1] : sharedBlock[idxsData];
		float valC = downWind ? sharedBlock[idxsData] : sharedBlock[idxsData + 1];

		float fluxRight = advectPPMFlux(grid.voxelSize, curVel, valL, valC, valR, *dt * 0.5f);

		// For the correct velocity, we need to do some neighbouring checks
		float velL = 0.0f;
		if (Neigh::has(curNeigh.getTypeLeft(), CHILD)) getChildValueWind(child, velfieldX, neigh, x - 1, y, z, LEFT);
		else fillNeighbourData(curNeigh.getOutsideLeft(), curNeigh.getTypeLeft(), bounds, velfieldX, idx, -1, p.totalSize, defVelX[y + grid.idxOffsetY]);

		// Now we want to check the flux from the otherside, so we turn it around
		downWind = velL < 0.0f;

		// If not downwind, we need to use extra Left
		float extraLeft = 0.0f;
		if (!downWind)
		{
			extraLeft = getValueExtraDirShared(p, level, neigh, arrayIn, sharedBlock, idx, idxsData, -1, -1, LEFT, windDir);
		}

		valL = downWind ? sharedBlock[idxsData + 1] : extraLeft;
		valR = downWind ? sharedBlock[idxsData - 1] : sharedBlock[idxsData];
		valC = downWind ? sharedBlock[idxsData] : sharedBlock[idxsData - 1];

		float fluxLeft = advectPPMFlux(grid.voxelSize, velL, valL, valC, valR, *dt * 0.5f);

		arrayOut[idx] = arrayIn[idx] - (*dt * 0.5f / grid.voxelSize) * (fluxRight - fluxLeft);

		//if (x == 0 && y == 18 && z == 0) printf("x %i y: %i, z %i value: %f, value2 %f, final %f, prev: %f, now: %f, vel %f, velL %f, valueL %f, valueC %f, valueR %f\n", x, y, z, fluxRight, fluxLeft, (dt / p.voxelSize) * (fluxRight - fluxLeft), arrayIn[idx], arrayOut[idx], velfieldX[idx], velL, valL, valC, valR);

		//if (x == 0 && z == p.sizeZ - 1) printf("x %i y: %i, z %i value: %f, value2 %f, final %f, prev: %f, now: %f, vel %f, velB %f, defvalue: %f, dt %f\n", x, y, z, fluxRight, fluxLeft, (*dt * 0.5f / p.voxelSize) * (fluxRight - fluxLeft), arrayIn[idx], arrayOut[idx], velfieldX[idx], velL, defaultVal[y], *dt);
		//if (x == 0  && z == p.sizeZ - 1) printf("x %i y: %i, z %i  value -1 %f, value here %f, left outside? %i, neigh left: %i()\n", x, y, z, sharedBlock[idxsData - 1], sharedBlock[idxsData], int(curNeigh.getOutsideLeft()), curNeigh.getData());

	}
}

__global__ void advectPPMY(const gridTable p, int level, 
	const float* __restrict__ arrayIn,
	float* __restrict__ arrayOut,
	const float* __restrict__ defaultVal,
	const float* __restrict__ velfieldY,
	const Neigh* __restrict__  neigh,
	const int* __restrict__ GHeight,
	const boundsEnv bounds,
	const float* dt,
	const direction windDir)
{
	// One shared for values
	extern __shared__ float sharedBlock[]; // Dynamic shared data
	const int sharedBlockWidth = blockDim.x + 2;
	int idxsData = threadIdx.x + 1 + (threadIdx.y + 1) * sharedBlockWidth;

	const gridData& grid = p.grid[level];
	const int gSize = grid.resDecrease == 1 ? 0 : grid.resDecrease;

	int x = threadIdx.x + blockDim.x * blockIdx.x + gSize;
	int y = threadIdx.y + blockDim.y * blockIdx.y;
	int z = int(ceilf(float(blockIdx.z) * grid.invBlockSpreadDepth)) + gSize; // Get z index from spread and block index on z dimension.
	int idx = grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset;
	int curZ = z;

	bool valid = true;
	bool inside = true;
	if (x >= grid.sizeX - gSize || y >= grid.sizeY || z >= grid.sizeZ - gSize) inside = false;
	else if (idx < grid.idxOffset) valid = false;

	if (!valid || !inside) idx = grid.idxOffset; // Set idx to default value if not valid

	for (; z < fminf(grid.sizeZ - gSize, ceilf(float(blockIdx.z + 1) * grid.invBlockSpreadDepth)) + gSize; z++)
	{
		if (curZ != z)
		{
			// Early birds can wait
			__syncthreads();
			if (inside) idx = grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset;
			if (idx < grid.idxOffset) valid = false, idx = grid.idxOffset;
			else valid = true;
			curZ = z;
		}

		Neigh curNeigh = neigh[idx];

		if (valid && inside) fillSharedNeigh(p, level, curNeigh, neigh, sharedBlock, arrayIn, (defaultVal ? defaultVal[y] : 0.0f), idx, x, y, z, bounds, windDir);
		__syncthreads();

		// We do not return, we just continue and wait for the rest of the threads. 
		if (!valid || !inside || isGroundGPU(grid, GHeight, x, y, z)) continue;

		// Downwind is when velocity is coming from the back
		// And since we are currently looking forward, downwind is moving with use thus positive
		bool downWind = velfieldY[idx] >= 0.0f;

		float extraUp = 0.0f;
		// If not downwind, we need to use extra Up
		if (!downWind) 
		{
			extraUp = getValueExtraDirShared(p, level, neigh, arrayIn, sharedBlock, idx, idxsData, getAdjustedOffsetX(p, level, z), sharedBlockWidth, UP, windDir);
		}

		float valD = downWind ? sharedBlock[idxsData - sharedBlockWidth] : extraUp;
		float valU = downWind ? sharedBlock[idxsData + sharedBlockWidth] : sharedBlock[idxsData];
		float valC = downWind ? sharedBlock[idxsData] : sharedBlock[idxsData + sharedBlockWidth];

		float fluxUp = advectPPMFlux(grid.voxelSize, velfieldY[idx], valD, valC, valU, *dt * 0.5f);

		// For the correct velocity, we need to do some neighbouring checks, cant be child because its just down
		float velD = fillNeighbourData(curNeigh.getOutsideDown(), curNeigh.getTypeDown(), bounds, velfieldY, idx, -getAdjustedOffsetX(p, level, z), p.totalSize, 0.0f);

		// Now we want to check the flux from the otherside, so we turn it around
		downWind = velD < 0.0f;

		// If not downwind, we need to use extra Down
		float extraDown = 0.0f;
		if (!downWind)
		{
			extraDown = getValueExtraDirShared(p, level, neigh, arrayIn, sharedBlock, idx, idxsData, -getAdjustedOffsetX(p, level, z), -sharedBlockWidth, DOWN, windDir);
		}

		valD = downWind ? sharedBlock[idxsData + sharedBlockWidth] : extraDown;
		valU = downWind ? sharedBlock[idxsData - sharedBlockWidth] : sharedBlock[idxsData];
		valC = downWind ? sharedBlock[idxsData] : sharedBlock[idxsData - sharedBlockWidth];

		float fluxDown = advectPPMFlux(grid.voxelSize, velD, valD, valC, valU, *dt * 0.5f);

		arrayOut[idx] = arrayIn[idx] - (*dt * 0.5f / grid.voxelSize) * (fluxUp - fluxDown);
		//if (x == 16 && y < 5 && z == 16) printf("x %i y: %i, z %i, outsideDown: %i, typeDown: %i value: %f, value2 %f, final %f, prev: %f, now: %f, vel %f, velB %f\n", x, y, z, int(curNeigh.getOutsideDown()), int(curNeigh.getTypeDown()), fluxUp, fluxDown, (dt / p.voxelSize) * (fluxUp - fluxDown), arrayIn[idx], arrayOut[idx], velfieldY[idx], velD);

		//if (x == 16 && y == 1 && z == 16) printf("x %i y: %i, z %i value: %f, value2 %f, final %f, prev: %f, now: %f, vel %f, velB %f\n", x, y, z, fluxUp, fluxDown, (dt / p.voxelSize) * (fluxUp - fluxDown), arrayIn[idx], arrayOut[idx], velfieldY[idx], velD);

	}

}

__global__ void advectPPMZ(const gridTable p, int level, 
	const float* __restrict__ arrayIn,
	float* __restrict__ arrayOut, 
	const float* __restrict__ defaultVal, 
	const float* __restrict__ velfieldZ, 
	const float* __restrict__ defVelZ, 
	const Neigh* __restrict__ neigh, 
	const int* __restrict__ GHeight,
	const boundsEnv bounds, 
	const float* dt,
	const direction windDir)
{
	const gridData& grid = p.grid[level];
	const bool gotChild = hasChild(p, level);
	const gridData& child = gotChild ? p.grid[level + 1] : grid;
	const int gSize = grid.resDecrease == 1 ? 0 : grid.resDecrease;

	int x = threadIdx.x + blockDim.x * blockIdx.x + gSize;
	int y = threadIdx.y + blockDim.y * blockIdx.y;
	int z = int(ceilf(float(blockIdx.z) * grid.invBlockSpreadDepth)) + gSize; // Get z index from spread and block index on z dimension.
	int idx = grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset;
	int curZ = z;
	bool valid = true;

	if (x >= grid.sizeX - gSize || y >= grid.sizeY || z >= grid.sizeZ - gSize) return; // Allowed to return de to no syncing in this kernel
	else if (idx < grid.idxOffset) valid = false, idx = grid.idxOffset; // We do want to continue if just inside a possible child

	// Make sure to not access nullptr
	float defaultValue = defaultVal ? defaultVal[y + grid.idxOffsetY] : 0.0f;
	Neigh curNeigh = neigh[idx];

	// Already set forward and current to the position where they can get easily swapped in the for loop
	// We need to check if the next one is a child, if so it needs different handling
	float forwardExtra = 0.0f;
	float forward = 0.0f;
	float current = 0.0f;
	float backward = 0.0f;
	float backwardExtra = 0.0f;

	// Only start filling if current idx is valid and inside
	if (valid)
	{
		if (Neigh::has(curNeigh.getTypeForward(), CHILD)) forwardExtra = windDir == NONE ? getChildValue(child, arrayIn, neigh, x, y, z + 1) : getChildValueWind(child, arrayIn, neigh, x, y, z + 1, windDir);
		else forwardExtra = fillNeighbourData(curNeigh.getOutsideForward(), curNeigh.getTypeForward(), bounds, arrayIn, idx, getAdjustedOffsetZ(p, level, x, y, z, idx), p.totalSize, defaultValue);
		if (Neigh::has(curNeigh.getTypeCurrent(), GROUND)) fillDataBoundCon(bounds.ground, forward, arrayIn[idx], defaultValue); // Fill forward if at ground
		else forward = arrayIn[idx];
		if (Neigh::has(curNeigh.getTypeBackward(), CHILD)) current = windDir == NONE ? getChildValue(child, arrayIn, neigh, x, y, z - 1) : getChildValueWind(child, arrayIn, neigh, x, y, z - 1, windDir);
		else current = fillNeighbourData(curNeigh.getOutsideBackward(), curNeigh.getTypeBackward(), bounds, arrayIn, idx, getAdjustedOffsetZ(p, level, x, y, z, idx, true), p.totalSize, defaultValue);
		backward = getValueExtraForwardBackward(p, level, neigh, bounds, arrayIn, defaultValue, idx, x, y, z, windDir, false);
	}

	for (; z < fminf(grid.sizeZ - gSize, ceilf(float(blockIdx.z + 1) * grid.invBlockSpreadDepth)) + gSize; z++)
	{
		const bool prevValid = valid;
		if (curZ != z)
		{
			idx = grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset;
			if (idx < grid.idxOffset) valid = false, idx = grid.idxOffset;
			else valid = true;
			curNeigh = neigh[idx];
			curZ = z;
		}

		// If previous was a child, but current is correct, we still have to fill all data
		if (!prevValid && valid)
		{
			if (Neigh::has(curNeigh.getTypeForward(), CHILD)) forward = windDir == NONE ? getChildValue(child, arrayIn, neigh, x, y, z + 1) : getChildValueWind(child, arrayIn, neigh, x, y, z + 1, windDir);
			else forward = fillNeighbourData(curNeigh.getOutsideForward(), curNeigh.getTypeForward(), bounds, arrayIn, idx, getAdjustedOffsetZ(p, level, x, y, z, idx), p.totalSize, defaultValue);
			if (Neigh::has(curNeigh.getTypeCurrent(), GROUND)) fillDataBoundCon(bounds.ground, current, arrayIn[idx], defaultValue); // Fill forward if at ground
			else current = arrayIn[idx];
			if (Neigh::has(curNeigh.getTypeBackward(), CHILD)) backward = windDir == NONE ? getChildValue(child, arrayIn, neigh, x, y, z - 1) : getChildValueWind(child, arrayIn, neigh, x, y, z - 1, windDir);
			else backward = fillNeighbourData(curNeigh.getOutsideBackward(), curNeigh.getTypeBackward(), bounds, arrayIn, idx, getAdjustedOffsetZ(p, level, x, y, z, idx, true), p.totalSize, defaultValue);
			backwardExtra = getValueExtraForwardBackward(p, level, neigh, bounds, arrayIn, defaultValue, idx, x, y, z, windDir, false);
		}
		else
		{
			backwardExtra = backward;
			backward = current;
			current = forward;
			forward = forwardExtra;
		}
		if (valid) forwardExtra = getValueExtraForwardBackward(p, level, neigh, bounds, arrayIn, defaultValue, idx, x, y, z, windDir);

		//if (z > 27 && y == 1 && x == 31) printf("x %i y: %i, z %i value: %f, value2 %f, final %f, FE %f, F %f, C %f, B %f, BE %f\n", x, y, z, 0.0f, 0.0f, (dt / p.voxelSize) * (0.0f - 0.0f), forwardExtra, forward, current, backward, backwardExtra);
		if (!valid || isGroundGPU(grid, GHeight, x, y, z)) continue;

		// Downwind is when velocity is coming from the back
		// And since we are currently looking forward, downwind is moving with use thus positive
		bool downWind = velfieldZ[idx] >= 0.0f;

		float valB = downWind ? backward : forwardExtra;
		float valF = downWind ? forward : current;
		float valC = downWind ? current : forward;

		float fluxForward = advectPPMFlux(grid.voxelSize, velfieldZ[idx], valB, valC, valF, *dt);

		// For the correct velocity, we need to do some neighbouring checks
		float velB = 0.0f;
		if (Neigh::has(curNeigh.getTypeBackward(), CHILD)) velB = getChildValueWind(child, velfieldZ, neigh, x, y, z, BACKWARD);
		else velB = fillNeighbourData(curNeigh.getOutsideBackward(), curNeigh.getTypeBackward(), bounds, velfieldZ, idx, getAdjustedOffsetZ(p, level, x, y, z, idx, true), p.totalSize, defVelZ[y + grid.idxOffsetY]);

		// Now we want to check the flux from the otherside, so we turn it around
		downWind = velB < 0.0f;

		valB = downWind ? forward : backwardExtra;
		valF = downWind ? backward : current;
		valC = downWind ? current : backward;

		float fluxBackward = advectPPMFlux(grid.voxelSize, velB, valB, valC, valF, *dt);


		arrayOut[idx] = arrayIn[idx] - (*dt / grid.voxelSize) * (fluxForward - fluxBackward);
		//if (x == 0 && y == 16) printf("x %i y: %i, z %i value: %f, value2 %f, final %f, prev: %f, now: %f, vel %f, velB %f\n", x, y, z, fluxForward, fluxBackward, (dt / p.voxelSize) * (fluxForward - fluxBackward), arrayIn[idx], arrayOut[idx], velfieldZ[idx], velB);
	}
}

__global__ void advectPrecipGPU(gridTable p, int level, const int* GHeight, float* Qj, const Neigh* neigh, const float* potTemp, const float* Qv,
	const float* pressuresAir, const float* groundP,const int type, const float* dt)
{
	const gridData& grid = p.grid[level];
	const int gSize = grid.resDecrease == 1 ? 0 : grid.resDecrease;
	int x = threadIdx.x + blockDim.x * blockIdx.x + gSize;
	int y = threadIdx.y + blockDim.y * blockIdx.y;
	int z = int(ceilf(float(blockIdx.z) * grid.invBlockSpreadDepth)) + gSize; // Get z index from spread and block index on z dimension.

	if (x >= grid.sizeX - gSize || y >= grid.sizeY || z >= grid.sizeZ - gSize) return; // Able to return due to no syncing of threads.

	for (; z < fminf(grid.sizeZ - gSize, ceilf(float(blockIdx.z + 1) * grid.invBlockSpreadDepth)) + gSize; z++)
	{
		int idx = grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset;
		if (idx < grid.idxOffset) continue;

		const bool up = !neigh[idx].getOutsideUp();
		const float QjC = Qj[idx];
		const float QjU = up ? Qj[idx + grid.sizeX] : 0.0f;

		// Continue if ground
		if (isGroundGPU(grid, GHeight, x, y, z)) continue;

		const int idxG = grid.indicesGround[x + z * grid.sizeX] + grid.idxOffsetGround;
		const int idxU = idx + getAdjustedOffsetX(p, level, z);

		float fallVel = 0.0f;
		float fallVelUp = 0.0f;

		float3 fallVelPrecip{ 0.0f };
		float3 fallVelPrecipUp{ 0.0f };

		// if, nah Im kidding
		{
			const float T = float(potTemp[idx]) * powf(pressuresAir[idx] / groundP[idxG], Constants::Rsd / Constants::Cpd);
			const float Tv = T * (0.608f * Qv[idx] + 1);
			const float density = pressuresAir[idx] * 100 / (Constants::Rsd * Tv); //Convert Pha to Pa

			fallVelPrecip = MForms::calculateFallingVelocity(QjC, QjC, QjC, density, type, gammaR, gammaS, gammaI);
		}
		if (up)
		{
			const float T = float(potTemp[idxU]) * powf(pressuresAir[idxU] / groundP[idxG], Constants::Rsd / Constants::Cpd);
			const float Tv = T * (0.608f * Qv[idxU] + 1);
			const float density = pressuresAir[idxU] * 100 / (Constants::Rsd * Tv); //Convert Pha to Pa

			fallVelPrecipUp = MForms::calculateFallingVelocity(QjU, QjU, QjU, density, type, gammaR, gammaS, gammaI);
		}

		switch (type)
		{
		case 0:
			fallVel = fallVelPrecip.x;
			fallVelUp = fallVelPrecipUp.x;
			break;
		case 1:
			fallVel = fallVelPrecip.y;
			fallVelUp = fallVelPrecipUp.y;
			break;
		case 2:
			fallVel = fallVelPrecip.z;
			fallVelUp = fallVelPrecipUp.z;
			break;
		default:
			break;
		}

		Qj[idx] -= *dt * fmin((fallVel / grid.voxelSize) * QjC, QjC); //Remove % of precip
		if (up)
		{
			Qj[idx] += *dt * fmin((fallVelUp / grid.voxelSize) * QjU, QjU); //Grab % of precip above
		}
	}
}

__global__ void applyPreconditionerGPU(gridTable p, int level, const int* GHeight, float* output, const float* precon, const float* div, float4* A)
{
	const gridData& grid = p.grid[level];
	int gSize = grid.resDecrease == 1 ? 0 : grid.resDecrease; // Ghost cell size

	int x = threadIdx.x + blockDim.x * blockIdx.x + gSize;
	int y = threadIdx.y + blockDim.y * blockIdx.y;
	int z = int(ceilf(float(blockIdx.z) * grid.invBlockSpreadDepth)) + gSize;  // Get z index from spread and block index on z dimension.

	if (x >= grid.sizeX - gSize || y >= grid.sizeY || z >= grid.sizeZ - gSize) return;

	for (; z < fminf(grid.sizeZ - gSize, ceilf(float(blockIdx.z + 1) * grid.invBlockSpreadDepth)) + gSize; z++)
	{
		int idx = grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset;
		if (idx < grid.idxOffset) continue;
		output[idx] = 0.0f;
		if (isGroundGPU(grid, GHeight, x, y, z)) continue;
		output[idx] = div[idx] * precon[idx];
	}
}

__global__ void dotProductGPU(gridTable p, int level, const int* GHeight, float* result, const float* a, const float* b)
{
	//To speed up dot product, we make all blocks sum up their values and then connect them together.
	//This is faster than 1 thead doing all the work.
	extern __shared__ float sresult[];
	int idxsData = threadIdx.x + threadIdx.y * blockDim.x;

	const gridData& grid = p.grid[level];
	const int gSize = grid.resDecrease == 1 ? 0 : grid.resDecrease;

	int x = threadIdx.x + blockDim.x * blockIdx.x + gSize;
	int y = threadIdx.y + blockDim.y * blockIdx.y;
	int z = int(ceilf(float(blockIdx.z) * grid.invBlockSpreadDepth)) + gSize; // Get z index from spread and block index on z dimension.

	bool valid = true;
	if (x >= grid.sizeX - gSize || y >= grid.sizeY || z >= grid.sizeZ - gSize) // Avoid outside access
	{
		x = 0; y = 0; z = 0; // Set every index to 0
		valid = false;
	}

	// We now add multiply and add the values on the z direction if there are any extra z values except the current one
	sresult[idxsData] = 0.0f;
	for (; z < fminf(grid.sizeZ - gSize, ceilf(float(blockIdx.z + 1) * grid.invBlockSpreadDepth)) + gSize; z++)
	{
		if (valid && !isGroundGPU(grid, GHeight, x, y, z))
		{
			const int idx = grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset;
			if (idx >= grid.idxOffset) sresult[idxsData] = a[idx] * b[idx];
		}
	}
	__syncthreads();

	// Now we did the dot product of every index in our block including the z side

	// We use a stride which has to be a power of 2, thus we increase just over the total threads and then decrease it
	int stride = 1;
	while (stride < blockDim.x * blockDim.y) stride <<= 1;
	stride >>= 1;

	// Basically, we grab half of the block, add all the values on the other side and repeat the process.
	for (int i = stride; i > 0; i >>= 1)
	{
		if (idxsData < i && idxsData + i < blockDim.x * blockDim.y && valid) // Second check is extra to make sure we don't access outside of our data
		{
			sresult[idxsData] += sresult[idxsData + i];
		}
		__syncthreads();
	}

	//Using atomicAdd(), we can safely add all block values to a singular value
	if (idxsData == 0 && valid)
	{
		atomicAdd(result, sresult[0]);
	}
}

__global__ void applyAGPU(gridTable p, int level, float* output, const float* input, const Neigh* neigh, const float4* A)
{
	//Using shared data and forward + backward due to input need from all direction
	extern __shared__ float sharedBlock[]; // Dynamic shared data
	const int sharedBlockWidth = blockDim.x + 2;
	int idxsData = threadIdx.x + 1 + (threadIdx.y + 1) * sharedBlockWidth;

	const gridData& grid = p.grid[level];
	const int gSize = grid.resDecrease == 1 ? 0 : grid.resDecrease;
	const bool gotChild = hasChild(p, level);
	const gridData& child = gotChild ? p.grid[level + 1] : grid;

	int x = threadIdx.x + blockDim.x * blockIdx.x + gSize;
	int y = threadIdx.y + blockDim.y * blockIdx.y;
	int z = int(ceilf(float(blockIdx.z) * grid.invBlockSpreadDepth)) + gSize; // Get z index from spread and block index on z dimension.
	int idx = grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset;
	int curZ = z;

	bool valid = true;
	bool inside = true;
	if (x >= grid.sizeX - gSize || y >= grid.sizeY || z >= grid.sizeZ - gSize) inside = false;
	else if (idx < grid.idxOffset) valid = false;

	if (!valid || !inside) idx = grid.idxOffset; // Set idx to default


	constexpr boundsEnv bounds = BOUNDSAPPLYA;
	Neigh currentNeigh = neigh[idx];

	float forward = 0.0f;
	float current = 0.0f;
	float backward = 0.0f;

	// Only start filling if current idx is valid and inside
	if (valid && inside)
	{
		if (Neigh::has(currentNeigh.getTypeCurrent(), GROUND)) fillDataBoundCon(bounds.ground, forward, input[idx], 0.0f);// Fill forward if at ground
		else forward = input[idx];
		if (Neigh::has(currentNeigh.getTypeBackward(), CHILD)) current = getChildValue(child, input, neigh, x, y, z - 1);
		else current = fillNeighbourData(currentNeigh.getOutsideBackward(), currentNeigh.getTypeBackward(), bounds, input, idx, getAdjustedOffsetZ(p, level, x, y, z, idx, true), p.totalSize, 0.0f);
	}

	for (; z < fminf(grid.sizeZ - gSize, ceilf(float(blockIdx.z + 1) * grid.invBlockSpreadDepth)) + gSize; z++)
	{
		const bool prevValid = valid;
		if (curZ != z)
		{
			__syncthreads();
			if (inside) idx = grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset;
			if (idx < grid.idxOffset) valid = false, idx = grid.idxOffset;
			else valid = true;
			currentNeigh = neigh[idx];
			curZ = z;
		}

		if (inside && valid)
		{
			// If previous was invalid, we need to again fill the values
			if (!prevValid)
			{
				if (Neigh::has(currentNeigh.getTypeBackward(), CHILD)) backward = getChildValue(child, input, neigh, x, y, z - 1);
				else backward = fillNeighbourData(currentNeigh.getOutsideBackward(), currentNeigh.getTypeBackward(), bounds, input, idx, getAdjustedOffsetZ(p, level, x, y, z, idx, true), p.totalSize, 0.0f);
				if (Neigh::has(currentNeigh.getTypeCurrent(), GROUND)) fillDataBoundCon(bounds.ground, current, input[idx], 0.0f);// Fill forward if at ground
				else current = input[idx];
			}
			else // Else we can re-use
			{
				backward = current;
				current = forward;
			}

			if (Neigh::has(currentNeigh.getTypeForward(), CHILD)) forward = getChildValue(child, input, neigh, x, y, z + 1);
			else forward = fillNeighbourData(currentNeigh.getOutsideForward(), currentNeigh.getTypeForward(), bounds, input, idx, getAdjustedOffsetZ(p, level, x, y, z, idx), p.totalSize, 0.0f);

			fillSharedNeigh(p, level, currentNeigh, neigh, sharedBlock, input, 0.0f, idx, x, y, z, bounds);
		}
		__syncthreads();

		// We do not return, since we still need to fill data
		if (!valid || !inside || Neigh::has(currentNeigh.getTypeCurrent(), GROUND)) continue;

		// TODO: left and backwards 0 when not sky?
		float4 ACur = A[idx];
		float ALeft = 0.0f;
		if (Neigh::has(currentNeigh.getTypeLeft(), CHILD)) ALeft = getChildValue(child, A, neigh, x - 1, y, z).x; // TODO, this instance of getChildValue can possibly just do 1 axis, maybe cheaper
		else ALeft = (!currentNeigh.getOutsideLeft() && Neigh::has(currentNeigh.getTypeLeft(), SKY)) ? A[idx - 1].x : 0;
		float ADown = (!currentNeigh.getOutsideDown() && Neigh::has(currentNeigh.getTypeDown(), SKY)) ? A[idx - getAdjustedOffsetX(p, level, z)].y : 0;
		float ABack = 0.0f;
		if (Neigh::has(currentNeigh.getTypeBackward(), CHILD)) ABack = getChildValue(child, A, neigh, x, y, z - 1).z;
		else ABack = (!currentNeigh.getOutsideBackward() && Neigh::has(currentNeigh.getTypeBackward(), SKY)) ? A[idx + getAdjustedOffsetZ(p, level, x, y, z, idx, true)].z : 0;

		float l = sharedBlock[idxsData - 1];
		float r = sharedBlock[idxsData + 1];
		float d = sharedBlock[idxsData - sharedBlockWidth];
		float u = sharedBlock[idxsData + sharedBlockWidth];
		float f = forward; //Useless, but to keep consistancy with naming
		float b = backward;


		output[idx] = ACur.w * current +
			((ALeft * l +
				ADown * d +
				ABack * b +
				ACur.x * r +
				ACur.y * u +
				ACur.z * f)
				);

		//if (x == 16 && z == 0 && y == 16) printf("x %i, y %i, z %i, ACur.w: %i, current: %f, output[] %f, l %f,d %f,b %f,r %f,u %f,f %f,\n", x, y, z, ACur.w, current, output[idx], l, d, b, r, u, f);
	}
}

__global__ void calculateDivergenceGPU(gridTable p, int level, const int* GHeight, float* divergence, const Neigh* neigh, const float* velX, const float* defVelX, const float* velY, const float* velZ, const float* defVelZ,
	const float* dens, const float* oldDens, const float* defaultDens)
{
	// Only shared block for the density, since the velocity uses different arrays.
	extern __shared__ float sharedBlock[]; // Dynamic shared data
	const int sharedBlockWidth = blockDim.x + 2;
	int idxsData = threadIdx.x + 1 + (threadIdx.y + 1) * sharedBlockWidth;

	const gridData& grid = p.grid[level];
	const int gSize = grid.resDecrease == 1 ? 0 : grid.resDecrease;
	const gridData& child = hasChild(p, level) ? p.grid[level + 1] : grid;

	int x = threadIdx.x + blockDim.x * blockIdx.x + gSize;
	int y = threadIdx.y + blockDim.y * blockIdx.y;
	int z = int(ceilf(float(blockIdx.z) * grid.invBlockSpreadDepth)) + gSize; // Get z index from spread and block index on z dimension.
	int idx = grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset;
	int curZ = z;

	bool valid = true;
	bool inside = true;
	if (x >= grid.sizeX - gSize || y >= grid.sizeY || z >= grid.sizeZ - gSize) inside = false;
	else if (idx < grid.idxOffset) valid = false;

	if (!valid || !inside) idx = grid.idxOffset; // If invalid set idx back to default.

	constexpr boundsEnv boundsDens = BOUNDSDENSITY;
	constexpr boundsEnv boundsVelXZ = BOUNDSVELXZ;
	constexpr boundsEnv boundsVelY = BOUNDSVELY;

	Neigh currentNeigh = neigh[idx];

	float forward = 0.0f;
	float current = 0.0f;
	float backward = 0.0f;

	// Only start filling if current idx is valid and inside
	if (valid && inside)
	{
		if (Neigh::has(currentNeigh.getTypeCurrent(), GROUND)) fillDataBoundCon(boundsDens.ground, forward, dens[idx], 1.0f);// Fill forward if at ground
		else forward = dens[idx];
		if (Neigh::has(currentNeigh.getTypeBackward(), CHILD)) current = getChildValue(child, dens, neigh, x, y, z - 1);
		else current = fillNeighbourData(currentNeigh.getOutsideBackward(), currentNeigh.getTypeBackward(), boundsDens, dens, idx, getAdjustedOffsetZ(p, level, x, y, z, idx, true), p.totalSize, 1.0f);
	}

	for (; z < fminf(grid.sizeZ - gSize, ceilf(float(blockIdx.z + 1) * grid.invBlockSpreadDepth)) + gSize; z++)
	{
		const bool prevValid = valid;
		if (curZ != z)
		{
			// Be polite and wait a second.
			__syncthreads();

			if (inside) idx = grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset;
			if (idx < grid.idxOffset) valid = false, idx = grid.idxOffset;
			else valid = true;
			currentNeigh = neigh[idx];
			curZ = z;
		}

		if (valid && inside)
		{
			if (!prevValid)
			{
				if (Neigh::has(currentNeigh.getTypeBackward(), CHILD)) backward = getChildValue(child, dens, neigh, x, y, z - 1);
				else backward = fillNeighbourData(currentNeigh.getOutsideBackward(), currentNeigh.getTypeBackward(), boundsDens, dens, idx, getAdjustedOffsetZ(p, level, x, y, z, idx, true), p.totalSize, 1.0f);
				if (Neigh::has(currentNeigh.getTypeCurrent(), GROUND)) fillDataBoundCon(boundsDens.ground, current, dens[idx], 1.0f);// Fill forward if at ground
				else current = dens[idx];
			}
			else
			{
				backward = current;
				current = forward;
			}
			if (Neigh::has(currentNeigh.getTypeForward(), CHILD)) forward = getChildValue(child, dens, neigh, x, y, z + 1);
			else forward = fillNeighbourData(currentNeigh.getOutsideForward(), currentNeigh.getTypeForward(), boundsDens, dens, idx, getAdjustedOffsetZ(p, level, x, y, z, idx), p.totalSize, 1.0f);
			
			fillSharedNeigh(p, level, currentNeigh, neigh, sharedBlock, dens, (defaultDens ? defaultDens[y] : 0.0f), idx, x, y, z, boundsDens);
		}
		__syncthreads();

		// We do not return, since we still need to fill data
		if (!valid || !inside || isGroundGPU(grid, GHeight, x, y, z)) continue;

		// Velocities
		float ul = 0.0f, ur = 0.0f, ud = 0.0f, uu = 0.0f, uf = 0.0f, ub = 0.0f;
		// Densities
		float dl = 0.0f, dr = 0.0f, dd = 0.0f, du = 0.0f, df = 0.0f, db = 0.0f;

		//if (z < 3 && y == 1) printf("x %i, y %i, z %i, outsideForward = %i, typeForward %i, backward %f, current %f, forward %f, oldDens %f\n", x, y, z, neigh[idx].forward.outside, neigh[idx].forward.type, backward, current, forward, oldDens[idx]);
		divergence[idx] = 0.0f;


		ur = velX[idx];// currentNeigh.getOutsideRight() ? (boundsVelXZ.sides == NEUMANN ? velX[idx - 1] : 0.0f) : velX[idx];// If outside and using NEUMANN, we use the previous, since current value is set to 0
		if (Neigh::has(currentNeigh.getTypeLeft(), CHILD)) getChildValueWind(child, velX, neigh, x - 1, y, z, LEFT);
		else ul = fillNeighbourData(currentNeigh.getOutsideLeft(), currentNeigh.getTypeLeft(), boundsVelXZ, velX, idx, -1, p.totalSize, defVelX[y]);
		uu = velY[idx];// currentNeigh.getOutsideUp() ? (boundsVelY.up == NEUMANN ? velY[idx - parent.sizeX] : 0.0f) : velY[idx]; // If outside and using NEUMANN, we use the previous, since current value is set to 0
		ud = fillNeighbourData(currentNeigh.getOutsideDown(), currentNeigh.getTypeDown(), boundsVelY, velY, idx, -getAdjustedOffsetX(p, level, z), p.totalSize, 0.0f);
		uf = velZ[idx];// currentNeigh.getOutsideForward() ? (boundsVelXZ.sides == NEUMANN ? velZ[idx - parent.sizeX * parent.sizeY] : 0.0f) : velZ[idx];// If outside and using NEUMANN, we use the previous, since current value
		if (Neigh::has(currentNeigh.getTypeBackward(), CHILD)) getChildValueWind(child, velZ, neigh, x, y, z - 1, BACKWARD);
		else ub = fillNeighbourData(currentNeigh.getOutsideBackward(), currentNeigh.getTypeBackward(), boundsVelXZ, velZ, idx, getAdjustedOffsetZ(p, level, x, y, z, idx, true), p.totalSize, defVelZ[y]);

		// Get correct densities
		dr = sharedBlock[idxsData + 1];
		dl = sharedBlock[idxsData - 1];
		du = sharedBlock[idxsData + sharedBlockWidth];
		dd = sharedBlock[idxsData - sharedBlockWidth];
		df = forward;
		db = backward;

		// Grab the harmonic mean of the densities and normalize
		dr = dr == 0.0f ? 0.0f : 2.0f / (1.0f / current + 1.0f / dr);
		dl = dl == 0.0f ? 0.0f : 2.0f / (1.0f / current + 1.0f / dl);
		du = du == 0.0f ? 0.0f : 2.0f / (1.0f / current + 1.0f / du);
		dd = dd == 0.0f ? 0.0f : 2.0f / (1.0f / current + 1.0f / dd);
		df = df == 0.0f ? 0.0f : 2.0f / (1.0f / current + 1.0f / df);
		db = db == 0.0f ? 0.0f : 2.0f / (1.0f / current + 1.0f / db);

		const float massFluxDiv = ((dr * ur - dl * ul) + (du * uu - dd * ud) + (df * uf - db * ub));



		//Change in density per second (which is why we use dt)
		const float densityChange = (current - oldDens[idx]) / (simDeltaTime * simSpeed);

		//Using divergence minus the change in compressibility
		//Dividing again by dt to get kg/m3*s2 instead of only s TODO: should we?
		divergence[idx] = (massFluxDiv - densityChange);
		//if (y >= 14 && x == 8 && z == 8) printf("x %i, y %i, z %i, massFluxDiv = %f, densChange %f, backward %f, current %f, forward %f, oldDens %f, divergence %f\n", x, y, z, massFluxDiv, densityChange, backward, current, forward, oldDens[idx], divergence[idx]);
		//if (y >= 14 && x == 8 && z == 8) printf("x %i, y %i, z %i, massFluxDiv = %f, densChange %f, dr %f,dl %f,du %f,dd %f,df %f,db %f\n", x, y, z, massFluxDiv, densityChange, ur, ul, uu, ud, uf, ub);
	}
}

__global__ void applyPresProjGPU(gridTable p, int level, const int* GHeight, const float* pressure, const Neigh* neigh, float* velX, float* velY, float* velZ, const float* density,const float* pressureEnv, const float dt, float* m_stor0)
{
	const gridData& grid = p.grid[level];
	const gridData& child = hasChild(p, level) ? p.grid[level + 1] : grid;
	int gSize = grid.resDecrease == 1 ? 0 : grid.resDecrease; // Ghost cell size
	int x = threadIdx.x + blockDim.x * blockIdx.x + gSize;
	int y = threadIdx.y + blockDim.y * blockIdx.y;
	int z = int(ceilf(float(blockIdx.z) * grid.invBlockSpreadDepth)) + gSize; // Get z index from spread and block index on z dimension.

	if (x >= grid.sizeX - gSize || y >= grid.sizeY || z >= grid.sizeZ - gSize) return; // Able to return due to no syncing

	// Neumann means no air flowing in or out due to doing - currentP at the end
	// Dirichlet means air flowing in or out
	constexpr boundsEnv boundsPresProj = BOUNDSPRESPROJ;
	constexpr boundsEnv boundsDens = BOUNDSDENSITY;

	for (; z < fminf(grid.sizeZ - gSize, ceilf(float(blockIdx.z + 1) * grid.invBlockSpreadDepth)) + gSize; z++)
	{
		if (isGroundGPU(grid, GHeight, x, y, z)) continue;
		const int idx = grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset;
		if (idx < grid.idxOffset) continue;

		Neigh currentNeigh = neigh[idx];

		// Pressures
		float pr = 0.0f, pu = 0.0f, pf = 0.0f;
		float currentP = pressure[idx];
		// Densities
		float dr = 0.0f, du = 0.0f, df = 0.0f;
		float currentD = density[idx];

		//If at the right or upper cell, we don't add any value
		if (Neigh::has(currentNeigh.getTypeRight(), CHILD)) getChildValue(child, pressure, neigh, x + 1, y, z);
		else pr = fillNeighbourData(currentNeigh.getOutsideRight(), currentNeigh.getTypeRight(), boundsPresProj, pressure, idx, 1, p.totalSize, 0.0f);
		pu = fillNeighbourData(currentNeigh.getOutsideUp(), currentNeigh.getTypeUp(), boundsPresProj, pressure, idx, getAdjustedOffsetX(p, level, z), p.totalSize, 0.0f);
		if (Neigh::has(currentNeigh.getTypeForward(), CHILD)) getChildValue(child, pressure, neigh, x, y, z + 1);
		else pf = fillNeighbourData(currentNeigh.getOutsideForward(), currentNeigh.getTypeForward(), boundsPresProj, pressure, idx, getAdjustedOffsetZ(p, level, x, y, z), p.totalSize, 0.0f);
		

		//Density at face
		if (Neigh::has(currentNeigh.getTypeRight(), CHILD)) getChildValue(child, density, neigh, x + 1, y, z);
		else dr = fillNeighbourData(currentNeigh.getOutsideRight(), currentNeigh.getTypeRight(), boundsDens, density, idx, 1, p.totalSize, 0.0f);
		du = fillNeighbourData(currentNeigh.getOutsideUp(), currentNeigh.getTypeUp(), boundsDens, density, idx, getAdjustedOffsetX(p, level, z), p.totalSize, 0.0f);
		if (Neigh::has(currentNeigh.getTypeForward(), CHILD)) getChildValue(child, density, neigh, x, y, z + 1);
		else df = fillNeighbourData(currentNeigh.getOutsideForward(), currentNeigh.getTypeForward(), boundsDens, density, idx, getAdjustedOffsetZ(p, level, x, y, z, idx), p.totalSize, 0.0f);
		// Calculate harmonic mean
		dr = dr == 0.0f ? currentD : 2.0f / (1.0f / currentD + 1.0f / dr);
		du = du == 0.0f ? currentD : 2.0f / (1.0f / currentD + 1.0f / du);
		df = df == 0.0f ? currentD : 2.0f / (1.0f / currentD + 1.0f / df);

		//Using dt to match dt used in divergence calculation
		//Dividing by density at cell faces gives for pressure effects
		// Due to boundary cases, we dont updateInput the + directions, also the reason why we reset them at the first place just before pressure projection loop
		if (!currentNeigh.getOutsideRight() && !Neigh::has(currentNeigh.getTypeRight(), GROUND))
		{
			velX[idx] += (pr - currentP) / dr;
		}
		if (!currentNeigh.getOutsideUp() && !Neigh::has(currentNeigh.getTypeUp(), GROUND))
		{
			velY[idx] += (pu - currentP) / du;
		}
		if (!currentNeigh.getOutsideForward() && !Neigh::has(currentNeigh.getTypeForward(), GROUND))
		{
			velZ[idx] += (pf - currentP) / df;
			m_stor0[idx] = (pf - currentP) / df;
		}

		//if (x == 31 && z == 16) printf("x %i, y %i, z %i, pressure[%i] = %e, pr %e, pu %e, pf %e, currentP %e, outside: %i\n", x, y, z, idx, pressure[idx], pr, pu, pf, currentP, neigh.getOutsideUp());
	}
}

__global__ void getMaxValue(const gridTable p, int level, const int* GHeight, float* output, const float* input)
{
	//To speed up getting the max value, we make all blocks sum up their values and then connect them together.
	//This is faster than 1 thread doing all the work.
	extern __shared__ float sresult[];
	int idxsData = threadIdx.x + threadIdx.y * blockDim.x;

	const gridData& grid = p.grid[level];
	const int gSize = grid.resDecrease == 1 ? 0 : grid.resDecrease;
	
	int x = threadIdx.x + blockDim.x * blockIdx.x + gSize;
	int y = threadIdx.y + blockDim.y * blockIdx.y;
	int z = int(ceilf(float(blockIdx.z) * grid.invBlockSpreadDepth)) + gSize; // Get z index from spread and block index on z dimension.

	bool valid = true;
	if (x >= grid.sizeX - gSize || y >= grid.sizeY || z >= grid.sizeZ - gSize) // Avoid outside access
	{
		x = 0; y = 0; z = 0; // Set every index to 0
		valid = false;
	}

	// We now check all the values on the z direction
	sresult[idxsData] = 0.0f;
	for (; z < fminf(grid.sizeZ - gSize, ceilf(float(blockIdx.z + 1) * grid.invBlockSpreadDepth)) + gSize; z++)
	{
		if (valid && !isGroundGPU(grid, GHeight, x, y, z))
		{
			const int idx = grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset;
			if (idx >= grid.idxOffset) sresult[idxsData] = fmaxf(sresult[idxsData], fabsf(input[idx]));
		}
	}
	__syncthreads();

	// Now we did the dot product of every index in our block including the z side

	// We use a stride which has to be a power of 2, thus we increase just over the total threads and then decrease it
	int stride = 1;
	while (stride < blockDim.x * blockDim.y) stride <<= 1;
	stride >>= 1;

	// Basically, we grab half of the block, add all the values on the other side and repeat the process.
	for (int i = stride; i > 0; i >>= 1)
	{
		if (idxsData < i && idxsData + i < blockDim.x * blockDim.y) // Second check is extra to make sure we don't access outside of our data
		{
			sresult[idxsData] = fmaxf(sresult[idxsData], sresult[idxsData + i]);
		}
		__syncthreads();
	}

	// Using atomicAdd(), we can safely add all block values to a singular value
	if (idxsData == 0 && valid)
	{
		//Using atomic max, supports only ints, so we cast sort of to float
		atomicMax((int*)&output[level], __float_as_int(sresult[0]));
		//This should work if we don't have negative numbers (which we should not have)
	}
}

__global__ void updatePandDiv(const gridTable p, int level, const int* GHeight, float* S1, float* S2, float* pressure, float* divergence, const float* s, const float* valZ)
{
	__shared__ float sresult;

	const gridData& grid = p.grid[level];
	const int gSize = grid.resDecrease == 1 ? 0 : grid.resDecrease;
	int x = threadIdx.x + blockDim.x * blockIdx.x + gSize;
	int y = threadIdx.y + blockDim.y * blockIdx.y;
	int z = int(ceilf(float(blockIdx.z) * grid.invBlockSpreadDepth)) + gSize; // Get z index from spread and block index on z dimension.


	if (threadIdx.x + threadIdx.y * blockDim.x == 0)
	{
		if (*S2 == 0.0f || *S2 != *S2 || *S1 != *S1)
		{
			printf("ERROR: S2 = 0.0f in updatePandDiv\n");
		}
		else sresult = *S1 / *S2;
	}

	__syncthreads();

	if (x >= grid.sizeX - gSize || y >= grid.sizeY || z >= grid.sizeZ - gSize) return; // We can return since we passed the syncing

	for (; z < fminf(grid.sizeZ - gSize, ceilf(float(blockIdx.z + 1) * grid.invBlockSpreadDepth)) + gSize; z++)
	{
		//Adding up pressure value and reducing residual value
		if (!isGroundGPU(grid, GHeight, x, y, z))
		{
			const int idx = grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset;
			if (idx >= grid.idxOffset)
			{
				pressure[idx] += sresult * s[idx];
				divergence[idx] -= sresult * valZ[idx];
			}
		}
	}
}

__global__ void endIteration(const gridTable p, int level, const int* GHeight, float* S1, float* S2, float* s, const float* valZ)
{
	__shared__ float sresult;

	const gridData& grid = p.grid[level];
	const int gSize = grid.resDecrease == 1 ? 0 : grid.resDecrease;
	int x = threadIdx.x + blockDim.x * blockIdx.x + gSize;
	int y = threadIdx.y + blockDim.y * blockIdx.y;
	int z = int(ceilf(float(blockIdx.z) * grid.invBlockSpreadDepth)) + gSize; // Get z index from spread and block index on z dimension.
	int curZ = z;

	if (threadIdx.x + threadIdx.y * blockDim.x == 0)
	{
		if (*S1 == 0.0f || *S2 != *S2 || *S1 != *S1)
		{
			printf("ERROR: S1 = 0.0f in endIteration\n");
		}
		else sresult = *S2 / *S1;
	}

	__syncthreads();

	if (x >= grid.sizeX - gSize || y >= grid.sizeY || z >= grid.sizeZ - gSize) return; // Return since we passed syncing

	for (; z < fminf(grid.sizeZ - gSize, ceilf(float(blockIdx.z + 1) * grid.invBlockSpreadDepth)) + gSize; z++)
	{
		if (!isGroundGPU(grid, GHeight, x, y, z))
		{
			const int idx = grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset;
			if (idx >= grid.idxOffset)
			{			
				//Setting search vector s
				s[idx] = valZ[idx] + sresult * s[idx];
			}
		}
	}

	if (x == 0 && y == 0 && curZ == 0)
	{
		*S1 = *S2;
	}
}

__global__ void updatePressure(gridTable p, int level, const int* GHeight, float* envPressure, const float* presProj)
{
	const gridData& grid = p.grid[level];
	const int gSize = grid.resDecrease == 1 ? 0 : grid.resDecrease;

	int x = threadIdx.x + blockDim.x * blockIdx.x + gSize;
	int y = threadIdx.y + blockDim.y * blockIdx.y;
	int z = int(ceilf(float(blockIdx.z) * grid.invBlockSpreadDepth)) + gSize; // Get z index from spread and block index on z dimension.

	if (x >= grid.sizeX - gSize || y >= grid.sizeY || z >= grid.sizeZ - gSize) return;

	for (; z < fminf(grid.sizeZ - gSize, ceilf(float(blockIdx.z + 1) * grid.invBlockSpreadDepth)) + gSize; z++)
	{
		if (!isGroundGPU(grid, GHeight, x, y, z))
		{
			int idx = grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset;
			if (idx >= grid.idxOffset) envPressure[idx] -= presProj[idx] / 100.0f; //Pa to Pha
		}
	}
}


//-------------------------------------GROUND-------------------------------------


__global__ void initGroundHeightGPU(const gridData grid, int* _GHeight, const float* noise, const float maxHeight)
{
	// Launched included ghost cells
	int x = threadIdx.x + blockDim.x * blockIdx.x;
	int z = threadIdx.z + blockDim.z * blockIdx.z;

    if (x >= grid.sizeX || z >= grid.sizeZ) return;

	// noise array is the full size of X * Z
	const int idxG = x + z * grid.sizeX;
	const int idx = grid.indicesGround[idxG] + grid.idxOffsetGround;
	if (idx >= grid.idxOffsetGround) _GHeight[idx] = static_cast<int>(roundf(noise[idxG] * maxHeight));
}

__global__ void resetValueInGround(const gridTable p, int level, float* array, const int* _GHeight)
{
	// Takes in the x and z axis so we work from ground upwards
	const gridData& grid = p.grid[level];
	const int gSize = grid.resDecrease == 1 ? 0 : grid.resDecrease;
	int x = threadIdx.x + blockDim.x * blockIdx.x + gSize;
	int z = threadIdx.z + blockDim.z * blockIdx.z + gSize;
    int y = 0;

    if (x >= grid.sizeX || z >= grid.sizeZ) return;

	for (; z < fminf(grid.sizeZ - gSize, ceilf(float(blockIdx.z + 1) * grid.invBlockSpreadDepth)) + gSize; z++)
	{
		const int idxG = grid.indicesGround[x + z * grid.sizeX] + grid.idxOffsetGround;
		if (idxG < grid.idxOffsetGround) continue; // In child

		int GHeight = fminf(_GHeight[idxG], grid.sizeY);
		while (y <= GHeight)
		{
			const int idx = grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset;
			array[idx] = 0.0f;
			y++;
		}
	}
}

__global__ void computeIsenTempGroundGPU(const gridTable p, int level, 
										 float* array,
                                         const float* isenTemp,
                                         const float* groundPressure,
                                         const float* pressures,
                                         const int* _GHeight)
{
	const gridData& grid = p.grid[level];
	const int gSize = grid.resDecrease == 1 ? 0 : grid.resDecrease;
	int x = threadIdx.x + blockDim.x * blockIdx.x + gSize;
	int z = threadIdx.z + blockDim.z * blockIdx.z + gSize;

    if (x >= grid.sizeX - gSize || z >= grid.sizeZ - gSize) return;

	for (; z < fminf(grid.sizeZ - gSize, ceilf(float(blockIdx.z + 1) * grid.invBlockSpreadDepth)) + gSize; z++)
	{
		const int idx = grid.indicesGround[x + z * grid.sizeX] + grid.idxOffsetGround;
		if (idx < grid.idxOffsetGround) continue; // In child
		const int GH = _GHeight[idx] + 1 >= grid.sizeY ? grid.sizeY - 1 : _GHeight[idx] + 1;
		const float T = MForms::potentialTemp(isenTemp[GH - 1] - 273.15f, groundPressure[idx], pressures[grid.indices[getIdx(grid, x, GH, z)] + grid.idxOffset]); // (No need for idx check since ground idx was valid)
		array[idx] = T + 273.15f;
	}
}

__global__ void setTempsAtGroundGPU(gridTable p, int level, const int* GHeight, float* potTemps, const float* groundTemps, const float* pressuresAir, const float* groundPressures)
{
	const gridData& grid = p.grid[level];
	const int gSize = grid.resDecrease == 1 ? 0 : grid.resDecrease;
	int x = threadIdx.x + blockDim.x * blockIdx.x + gSize;
	int z = threadIdx.z + blockDim.z * blockIdx.z + gSize;

	if (x >= grid.sizeX - gSize || z >= grid.sizeZ - gSize) return;

	for (; z < fminf(grid.sizeZ - gSize, ceilf(float(blockIdx.z + 1) * grid.invBlockSpreadDepth)) + gSize; z++)
	{
		const int Gidx = grid.indicesGround[x + z * grid.sizeX] + grid.idxOffsetGround;
		if (Gidx < grid.idxOffsetGround) continue; // In child

		const int y = GHeight[Gidx] + 1;
		const int idx = getIdx(grid, x, y, z);
		if (y >= grid.sizeY - 1) continue;

		const float T = MForms::potentialTemp(groundTemps[Gidx] - 273.15f, pressuresAir[idx], groundPressures[Gidx]) + 273.15f;
		const float dif2 = potTemps[idx] - T;
		potTemps[idx] -= dif2 * fminf(1.0f, simDeltaTime * simSpeed);
	}
}


//-------------------------------------OTHER-------------------------------------

__global__ void calculateCloudCoverGPU(gridTable p, int level, float* output, const float* Qc, const float* Qw, const int* GHeight)
{
	const gridData& grid = p.grid[level];
	const int gSize = grid.resDecrease == 1 ? 0 : grid.resDecrease;
	int x = threadIdx.x + blockDim.x * blockIdx.x + gSize;
	int z = threadIdx.z + blockDim.z * blockIdx.z + gSize;

	if (x >= grid.sizeX - gSize || z >= grid.sizeZ - gSize) return;

	for (; z < fminf(grid.sizeZ - gSize, ceilf(float(blockIdx.z + 1) * grid.invBlockSpreadDepth)) + gSize; z++)
	{
		const int idxG = grid.indicesGround[x + z * grid.sizeX] + grid.idxOffsetGround;
		if (idxG < grid.idxOffsetGround) continue; // In child

		float totalCloudContent = 0.0f;
		const float qfull = 1.2f; // a threshold value where all incoming radiation is reflected by cloud matter: http://meto.umd.edu/~zli/PDF_papers/Li%20Nature%20Article.pdf
		int y = GHeight[idxG] + 1;
		int idx = grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset; // Should be valid because ground idx is valid
		for (; y < grid.sizeY; y++)
		{
			totalCloudContent += (Qc[idx] + Qw[idx]) * grid.voxelSize;
			idx += getAdjustedOffsetX(p, level, z); // Should be cheaper than lookup
		}
		output[idxG] = fmin(totalCloudContent / qfull, 1.0f);
	}
}

__global__ void calculateGroundTempGPU(gridTable p, int level, float* groundT, const float irridiance, const float* LC)
{
	const gridData& grid = p.grid[level];
	const int gSize = grid.resDecrease == 1 ? 0 : grid.resDecrease;
	int x = threadIdx.x + blockDim.x * blockIdx.x + gSize;
	int z = threadIdx.z + blockDim.z * blockIdx.z + gSize;

	if (x >= grid.sizeX - gSize || z >= grid.sizeZ - gSize) return;

	for (; z < fminf(grid.sizeZ - gSize, ceilf(float(blockIdx.z + 1) * grid.invBlockSpreadDepth)) + gSize; z++)
	{
		const int idxG = grid.indicesGround[x + z * grid.sizeX] + grid.idxOffsetGround;
		if (idxG < grid.idxOffsetGround) continue; // In child

		const float groundTemp = groundT[idxG];
		const float absorbedRadiationAlbedo = 0.25f;  //How much light is reflected back? 0 = absorbes all, 1 = reflects all
		const float groundThickness = 1.0f; //Just used 1 meter
		const float densityGround = 1500.0f;
		const double T4 = groundTemp * groundTemp * groundTemp * groundTemp;

		groundT[idxG] += simSpeed * simDeltaTime * ((1 - LC[idxG]) * (((1 - absorbedRadiationAlbedo) * irridiance - Constants::ge * Constants::oo * T4) / (groundThickness * densityGround * Constants::Cpds)));
	}
}

__global__ void buoyancyGPU(const gridTable p, int level, const int* GHeight, float* velY, const Neigh* neigh, const float* potTemp, const float* Qv, const float* Qr, const float* Qs, const float* Qi,
	const float* defTemp, const float* defQv, const float* pressures, const float* groundP, float* buoyancyStor)
{
	extern __shared__ float sharedBlock[];

	float* sharedBlockQv = (float*)sharedBlock;
	float* sharedBlockT = (float*)&sharedBlock[(blockDim.x + 2) * (blockDim.y + 2)]; // Offset T array
	const int sharedBlockWidth = blockDim.x + 2;
	int idxsData = threadIdx.x + 1 + (threadIdx.y + 1) * sharedBlockWidth;

	constexpr boundsEnv boundsBuoyancy = BOUNDSBUOYANCY;

	const gridData& grid = p.grid[level];
	const int gSize = grid.resDecrease == 1 ? 0 : grid.resDecrease;
	const bool gotChild = hasChild(p, level);
	const gridData& child = gotChild ? p.grid[level + 1] : grid;
	int x = threadIdx.x + blockDim.x * blockIdx.x + gSize;
	int y = threadIdx.y + blockDim.y * blockIdx.y;
	int z = int(ceilf(float(blockIdx.z) * grid.invBlockSpreadDepth)) + gSize; // Get z index from spread and block index on z dimension.
	int idx = grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset;
	int curZ = z;

	bool valid = true;
	bool inside = true;
	if (x >= grid.sizeX - gSize || y >= grid.sizeY || z >= grid.sizeZ - gSize) inside = false;
	else if (idx < grid.idxOffset) valid = false;

	if (!valid || !inside) idx = grid.idxOffset; // Set idx back to default if invalid

	float defaultValueTemp = defTemp && inside ? defTemp[y] : 0.0f;
	float defaultValueQv = defQv && inside ? defQv[y] : 0.0f;
	Neigh currentNeigh = neigh[idx];

	float forwardQv = 0.0f;
	float forwardT = 0.0f;
	float currentQv = 0.0f;
	float currentT = 0.0f;
	float backwardQv = 0.0f;
	float backwardT = 0.0f;

	// Only start filling if current idx is valid and inside
	if (valid && inside)
	{
		const bool isCGround = Neigh::has(currentNeigh.getTypeCurrent(), GROUND);
		const bool isBackChild = Neigh::has(currentNeigh.getTypeBackward(), CHILD);
		forwardQv = isCGround ? fillDataBoundConRet(boundsBuoyancy.ground, Qv[idx], defaultValueQv) : Qv[idx];
		forwardT = isCGround ? fillDataBoundConRet(boundsBuoyancy.ground, potTemp[idx], defaultValueTemp) : potTemp[idx];
		currentQv = isBackChild ? getChildValue(child, Qv, neigh, x, y, z - 1) : fillNeighbourData(currentNeigh.getOutsideBackward(), currentNeigh.getTypeBackward(), boundsBuoyancy, Qv, idx, getAdjustedOffsetZ(p, level, x, y, z, idx, true), p.totalSize, defaultValueQv);
		currentT = isBackChild ? getChildValue(child, potTemp, neigh, x, y, z - 1) : fillNeighbourData(currentNeigh.getOutsideBackward(), currentNeigh.getTypeBackward(), boundsBuoyancy, potTemp, idx, getAdjustedOffsetZ(p, level, x, y, z, idx, true), p.totalSize, defaultValueTemp);
	}

	for (; z < fminf(grid.sizeZ - gSize, ceilf(float(blockIdx.z + 1) * grid.invBlockSpreadDepth)) + gSize; z++)
	{
		const bool prevValid = valid;
		if (curZ != z)
		{
			// Early birds can wait
			__syncthreads();
			if (inside) idx = grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset;
			if (idx < grid.idxOffset) valid = false, idx = grid.idxOffset;
			else valid = true;

			currentNeigh = neigh[idx];
			curZ = z;
		}

		const float currentVelY = velY[idx];

		const bool up = !currentNeigh.getOutsideUp();
		const bool down = !(currentNeigh.getOutsideDown() || !Neigh::has(currentNeigh.getTypeDown(), SKY));

		const float groundPs = groundP[x + z * grid.sizeX];
		const float psC = pressures[idx];
		const float psU = up && valid ? pressures[idx + grid.sizeX] : psC;
		const float psD = down && valid ? pressures[idx - grid.sizeX] : psC;

		if (inside && valid)
		{
			// If previous was invalid, we need to fill the data from scratch
			if (!prevValid)
			{
				const bool isCGround = Neigh::has(currentNeigh.getTypeCurrent(), GROUND);
				const bool isBackChild = Neigh::has(currentNeigh.getTypeBackward(), CHILD);
				backwardQv = isBackChild ? getChildValue(child, Qv, neigh, x, y, z - 1) : fillNeighbourData(currentNeigh.getOutsideBackward(), currentNeigh.getTypeBackward(), boundsBuoyancy, Qv, idx, getAdjustedOffsetZ(p, level, x, y, z, idx, true), p.totalSize, defaultValueQv);
				backwardT = isBackChild ? getChildValue(child, potTemp, neigh, x, y, z - 1) : fillNeighbourData(currentNeigh.getOutsideBackward(), currentNeigh.getTypeBackward(), boundsBuoyancy, potTemp, idx, getAdjustedOffsetZ(p, level, x, y, z, idx, true), p.totalSize, defaultValueTemp);
				currentQv = isCGround ? fillDataBoundConRet(boundsBuoyancy.ground, Qv[idx], defaultValueQv) : Qv[idx];
				currentT = isCGround ? fillDataBoundConRet(boundsBuoyancy.ground, potTemp[idx], defaultValueTemp) : potTemp[idx];

			}
			else
			{
				currentQv = forwardQv;
				currentT = forwardT;
				backwardQv = currentQv;
				backwardT = currentT;
			}

			// Fill Forward
			if (Neigh::has(currentNeigh.getTypeForward(), CHILD))
			{
				forwardQv = getChildValue(child, Qv, neigh, x, y, z + 1);
				forwardT = getChildValue(child, potTemp, neigh, x, y, z + 1);
			}
			else
			{
				int offsetZ = getAdjustedOffsetZ(p, level, x, y, z, idx);
				forwardQv = fillNeighbourData(currentNeigh.getOutsideForward(), currentNeigh.getTypeForward(), boundsBuoyancy, Qv, idx, offsetZ, p.totalSize, defaultValueQv);
				forwardT = fillNeighbourData(currentNeigh.getOutsideForward(), currentNeigh.getTypeForward(), boundsBuoyancy, potTemp, idx, offsetZ, p.totalSize, defaultValueTemp);
			}

			fillSharedNeigh(p, level, currentNeigh, neigh, sharedBlockQv, Qv, defaultValueQv, idx, x, y, z, boundsBuoyancy);
			fillSharedNeigh(p, level, currentNeigh, neigh, sharedBlockT, potTemp, defaultValueTemp, idx, x, y, z, boundsBuoyancy);
		}
		__syncthreads();

		// We do not return, we just continue 
		if (!valid || !inside || isGroundGPU(grid, GHeight, x, y, z)) continue;

		// If the type is a solid, we do not want to account for it
		const bool l = !(boundsBuoyancy.sides == DIRICHLET && currentNeigh.getOutsideLeft()) && Neigh::has(currentNeigh.getTypeLeft(), SKY);
		const bool r = !(boundsBuoyancy.sides == DIRICHLET && currentNeigh.getOutsideRight()) && Neigh::has(currentNeigh.getTypeRight(), SKY);
		const bool b = !(boundsBuoyancy.sides == DIRICHLET && currentNeigh.getOutsideBackward()) && Neigh::has(currentNeigh.getTypeBackward(), SKY);
		const bool f = !(boundsBuoyancy.sides == DIRICHLET && currentNeigh.getOutsideForward()) && Neigh::has(currentNeigh.getTypeForward(), SKY);
		const int validEnv = int(l) + int(r) + int(b) + int(f);

		// If nothing around is valid, final result will just be 0
		if (validEnv == 0)
		{
			buoyancyStor[idx] = 0.0f;
			continue;
		}

		//if (z == 15 && x == 0) printf("x %i, y %i, z %i, forwardT %f, currentT %f, backwardT %f, forwardQv %f, currentQv %f, backwardQv %f\n", x, y, z, forwardT, currentT, backwardT, forwardQv, currentQv,backwardQv);
		//if (z == 15 && x == 0) printf("x %i, y %i, z %i, l %i, r %i, b %i, f% i, validEnv %i\n", x, y, z, l, r, b, f, validEnv);


		// ------------ QV ------------

		//Vapor environment and Vapor Parcel
		float Qenv = 0.0f;
		float QenvUp = 0.0f, QenvDown = 0.0f;
		float QP = 0.0f;

		QP = sharedBlockQv[idxsData];

		Qenv = (sharedBlockQv[idxsData + 1] + sharedBlockQv[idxsData - 1] + forwardQv + backwardQv) / validEnv;
		QenvUp = sharedBlockQv[idxsData + sharedBlockWidth];
		QenvDown = sharedBlockQv[idxsData - sharedBlockWidth];


		// ------------ Temp ------------

		// Calculate real temperatures from the potential temps
		const float TDown = sharedBlockT[idxsData - sharedBlockWidth] * powf(psD / groundPs, Constants::Rsd / Constants::Cpd);
		const float T = sharedBlockT[idxsData] * powf(psC / groundPs, Constants::Rsd / Constants::Cpd);
		const float TUp = sharedBlockT[idxsData + sharedBlockWidth] * powf(psU / groundPs, Constants::Rsd / Constants::Cpd);

		// Temp for up and down based on adiabatics
		float Tadiab = sharedBlockT[idxsData], TadiabUp = sharedBlockT[idxsData], TadiabDown = sharedBlockT[idxsData];
		// Environment Temp
		float Tenv = 0.0f;
		float TenvUp = 0.0f, TenvDown = 0.0f;
		Tenv = (sharedBlockT[idxsData + 1] + sharedBlockT[idxsData - 1] + forwardT + backwardT) / validEnv;
		TenvUp = sharedBlockT[idxsData + sharedBlockWidth];
		TenvDown = sharedBlockT[idxsData - sharedBlockWidth];



		if (down)
		{
			//If going downwards, we still check if this downwards parcel would be saturated
			if ((T < 0.0f && QP >= MForms::wi((TDown - 273.15f), psD)) || QP >= MForms::ws((TDown - 273.15f), psD))
			{
				//Need real temperature to calculate moist adiabatic
				TadiabDown = T - MForms::MLR(T - 273.15f, psC) * (psC - psD);
				//Convert back to potTemp
				TadiabDown = TadiabDown * powf(groundPs / psD, Constants::Rsd / Constants::Cpd);
			}
		}
		if (up)
		{
			//Vapor amount would be greater than downwards temp could hold, so we use moist adiabatic
			if ((T < 0.0f && QP >= MForms::wi((TUp - 273.15f), psU)) || QP >= MForms::ws((TUp - 273.15f), psU))
			{
				//Need real temperature to calculate moist adiabatic
				TadiabUp = MForms::MLR(T - 273.15f, psC) * (psU - psC) + T;
				//Convert back to potTemp
				TadiabUp = TadiabUp * powf(groundPs / psU, Constants::Rsd / Constants::Cpd);
			}
		}


		// ------------ Buoyancy ------------


		// Seperate buoyancies
		float B = 0.0f, BUp = 0.0f, BDown = 0.0f;

		const float totalQ = Qr[idx] + Qs[idx] + Qi[idx]; // Reducing buoyancy by how much mixing ratio is in the air, kind of a test
		if (down)
		{
			//Temp parcel and Temp environment
			const float VTP = TadiabDown * (1.0f + 0.608f * QP);
			const float VTE = TenvDown * (1.0f + 0.608f * QenvDown);
			BDown = Constants::g * ((VTP - VTE) / VTE) - totalQ * Constants::g;
		}
		{
			//Temp parcel and Temp environment
			const float VTP = Tadiab * (1.0f + 0.608f * QP);
			const float VTE = Tenv * (1.0f + 0.608f * Qenv);
			B = Constants::g * ((VTP - VTE) / VTE) - totalQ * Constants::g;
		}
		if (up)
		{
			//Temp parcel and Temp environment
			const float VTP = TadiabUp * (1.0f + 0.608f * QP);
			const float VTE = TenvUp * (1.0f + 0.608f * QenvUp);
			BUp = Constants::g * ((VTP - VTE) / VTE) - totalQ * Constants::g;
		}


		// Now we calculate if we use up or down, this depends if the parcel on the current levels is going up or down
		float buoyancyFinal = B;

		//Using the velocity, we track if the parcel is already going up or down, suggesting which layer we are about to enter.
		if (currentVelY > 0.0f) {
			buoyancyFinal = BUp; //Going up, thus use the buoyancy from above, if it is much warmer, this will be negative, meaning descending of parcel
		}
		else if (currentVelY < 0.0f) {
			buoyancyFinal = BDown; //Going up, thus buoyancy from below, if it is much colder, this will be positive, meaning rising of parcel again
		}
		//if (z < 5 && x == 16 && y == 16) printf("x %i, y %i, z %i, buoyancyFinal %f, Tadiab %f, Tenv %f, QP %f, Qenv %f, Tenv1 %f, Tenv-1 %f, forwardT %f, backwardT %f, validEnv %i\n", x, y, z, buoyancyFinal, TadiabUp, TenvUp, QP, QenvUp, sharedBlockT[idxsData + 1], sharedBlockT[idxsData - 1], forwardT, backwardT, validEnv);

		// With the correct buoyancy applied we could just insert it into the velocity, yet this causes a lot of back and forwarding.
		// Instead, we limit this back and forwarding
		// When we change the velocity due to buoyancy too much (going from positive to negative of visa versa), we just set velocity to 0.
		// This makes the air much more stable

		float change = buoyancyFinal * simDeltaTime * simSpeed;
		if ((up && currentVelY > 0.0f && -change > currentVelY) || (down && currentVelY < 0.0f && -change < currentVelY))
		{
			change = -velY[idx]; //TODO: remove velY or currentVelY? Probably velY to make cap stronger
		}

		//if (z < 15 && x == 16 && y == 16) printf("x %i, y %i, z %i, up %i, down %i, velY %f, change %f\n", x, y, z, up, down, velY[idx], change);

		buoyancyStor[idx] = change; // For debug
		velY[idx] += change;
	}
}

__global__ void addHeatGPU(gridTable p, int level, const float* _Qv, float* potTemp, float* condens, float* depos, float* freeze)
{
	gridData& grid = p.grid[level];
	int gSize = grid.resDecrease == 1 ? 0 : grid.resDecrease; // Ghost cell size
	int x = threadIdx.x + blockDim.x * blockIdx.x + gSize;
	int y = threadIdx.y + blockDim.y * blockIdx.y;
	int z = int(ceilf(float(blockIdx.z) * grid.invBlockSpreadDepth)) + gSize;  // Get z index from spread and block index on z dimension.

	if (x >= grid.sizeX - gSize || y >= grid.sizeY || z >= grid.sizeZ - gSize) return;

	for (; z < fminf(grid.sizeZ, ceilf(float(blockIdx.z + 1) * grid.invBlockSpreadDepth)) + gSize; z++)
	{
		int idx = grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset;
		if (idx < grid.idxOffset) continue;

		const float Qv = _Qv[idx];
		const float Mair = 0.02896f; //In kg/mol
		const float Mwater = 0.01802f; //In kg/mol
		const float XV = (Qv / Mwater) / ((Qv / Mwater) + (1 - Qv) / Mair);
		const float Mth = XV * Mwater + (1 - XV) * Mair;
		const float Yair = 1.4f, yV = 1.33f;
		const float YV = XV * (Mwater / Mth); //Mass fraction of vapor
		const float yth = YV * yV + (1 - YV) * Yair; //Weighted average

		const float cpth = yth * Constants::R / (Mth * (yth - 1)); // Get specific gas constant

		float sumPhaseheat = 0.0f;

		sumPhaseheat += MForms::Lwater(potTemp[idx] - 273.15f) / cpth * condens[idx];
		sumPhaseheat += MForms::Lice(potTemp[idx] - 273.15f) / cpth * depos[idx];
		sumPhaseheat += Constants::Lf / cpth * freeze[idx];

		condens[idx] = 0.0f;
		freeze[idx] = 0.0f;
		depos[idx] = 0.0f;

		potTemp[idx] += sumPhaseheat;
	}
}

__global__ void computeNeighbourGPU(gridTable p, int level, const int* GHeight, Neigh* Neigh)
{
	gridData& grid = p.grid[level];
	bool gotChild = hasChild(p, level);
	gridData& child = gotChild ? p.grid[level + 1] : grid;
	int gSize = grid.resDecrease == 1 ? 0 : grid.resDecrease; // Ghost cell size

	int x = threadIdx.x + blockDim.x * blockIdx.x + gSize;
	int y = threadIdx.y + blockDim.y * blockIdx.y;
	int z = int(ceilf(float(blockIdx.z) * grid.invBlockSpreadDepth)) + gSize;  // Get z index from spread and block index on z dimension.

	if (x >= grid.sizeX - gSize || y >= grid.sizeY || z >= grid.sizeZ - gSize) return;

	for (; z < fminf(grid.sizeZ, ceilf(float(blockIdx.z + 1) * grid.invBlockSpreadDepth)) + gSize; z++)
	{
		// Make sure the cells on the edges (next to ghost cells) will also do the ghost cells since I do not launch those cells 
		int secondX = x - gSize == 0 ? 0 : (x + gSize == grid.sizeX - 1 ? x + gSize : x);
		int secondZ = z - gSize == 0 ? 0 : (z + gSize == grid.sizeZ - 1 ? z + gSize : z);

		// If not on the edge, everything will just be normal x and normal z
		for (int nX = fminf(x, secondX); nX <= fmaxf(x, secondX); nX++)
		{
			for (int nZ = fminf(z, secondZ); nZ <= fmaxf(z, secondZ); nZ++)
			{
				bool ghost = nX != x || nZ != z; // Its ghost cells if we changed from original coordinate
				bool isChildCell = false;


				int idx = grid.indices[getIdx(grid, nX, y, nZ)] + grid.idxOffset;
				//printf("Grid: %i, x %i, y %i z %i, ghost: %i, idx: %i\n", level, nX, y, nZ, int(ghost), idx);
				if (idx < grid.idxOffset) continue;

				const bool currentG = isGroundGPU(grid, GHeight, nX, y, nZ);

				//if (y < 2) printf("x %i,y % i z %i, currentG %i\n", nX, y, nZ, int(currentG));


				// Set all outside bools
				// And set types to be GROUND if they are ground OR with all but up, when current is ground

				envType type;
				Neigh::getEnvType(type, currentG, ghost, false);
				Neigh[idx].setCurrent(false, type);

				// Check if in the relexation zone or next to it, cant be a child if so.
				bool left = nX <= gSize;
				bool right = nX >= grid.sizeX - gSize - 1;
				bool down = y == 0;
				bool up = y == grid.sizeY - 1;
				bool back = nZ <= gSize;
				bool forward = nZ >= grid.sizeZ - gSize - 1;
				
				ghost = nX - 1 < gSize || nZ < gSize || nX - 1 >= grid.sizeX - gSize || nZ >= grid.sizeZ - gSize;
				isChildCell = left || ghost ? false : gotChild && isInChild(child, nX - 1, nZ);
				Neigh::getEnvType(type, (left && currentG) || (!left && isGroundGPU(grid, GHeight, nX - 1, y, nZ)), ghost, isChildCell);
				Neigh[idx].setLeft(nX == 0, type);

				ghost = nX + 1 < gSize || nZ < gSize || nX + 1 >= grid.sizeX - gSize || nZ >= grid.sizeZ - gSize;
				isChildCell = right || ghost ? false : gotChild && isInChild(child, nX + 1, nZ);
				Neigh::getEnvType(type, (right && currentG) || (!right && isGroundGPU(grid, GHeight, nX + 1, y, nZ)), ghost, isChildCell);
				Neigh[idx].setRight(nX == grid.sizeX - 1, type);

				ghost = nX != x || nZ != z;
				isChildCell = down || ghost ? false : gotChild && isInChild(child, nX, nZ);
				Neigh::getEnvType(type, (down && currentG) || (!down && isGroundGPU(grid, GHeight, nX, y - 1, nZ)), ghost, isChildCell);
				Neigh[idx].setDown(y == 0, type);

				ghost = nX != x || nZ != z;
				isChildCell = up || ghost ? false : gotChild && isInChild(child, nX, nZ);
				Neigh::getEnvType(type, (up && currentG) || (!up && isGroundGPU(grid, GHeight, nX, y + 1, nZ)), ghost, isChildCell);
				Neigh[idx].setUp(y == grid.sizeY - 1, type);

				ghost = nX < gSize || nZ - 1 < gSize || nX >= grid.sizeX - gSize || nZ - 1 >= grid.sizeZ - gSize;
				isChildCell = back || ghost ? false : gotChild && isInChild(child, nX, nZ - 1);
				Neigh::getEnvType(type, (back && currentG) || (!back && isGroundGPU(grid, GHeight, nX, y, nZ - 1)), ghost, isChildCell);
				Neigh[idx].setBackward(nZ == 0, type);

				//if (ghost && level == 1) printf("Grid: %i x %i, y %i z %i, type forward: %i, forward Is ghost: %i, Data %u\n", level, nX, y, nZ, Neigh[idx].getTypeForward(), Neigh::has(Neigh[idx].getTypeForward(), GHOST), Neigh[idx].getData());
				
				ghost = nX < gSize || nZ + 1 < gSize || nX >= grid.sizeX - gSize || nZ + 1 >= grid.sizeZ - gSize;
				isChildCell = forward || ghost ? false : gotChild && isInChild(child, nX, nZ + 1);
				Neigh::getEnvType(type, (forward && currentG) || (!forward && isGroundGPU(grid, GHeight, nX, y, nZ + 1)), ghost, isChildCell);
				Neigh[idx].setForward(nZ == grid.sizeZ - 1, type);


				//if (isInChild(child, nX, nZ)) printf("Grid: %i, x %i, y %i z %i, RightType: %i Down is ground: %i, Data: %u\n", level, nX, y, nZ, Neigh[idx].getTypeRight(), Neigh::has(Neigh[idx].getTypeDown(), GROUND), Neigh[idx].getData());
			}
		}
	}
}



__global__ void initAMatrix(const gridTable p, int level, const int* GHeight, float4* A, const Neigh* neigh, const float* density, const float* defDens)
{
	extern __shared__ float sharedBlock[];
	const int sharedBlockWidth = blockDim.x + 2;
	int idxsData = threadIdx.x + 1 + (threadIdx.y + 1) * sharedBlockWidth;

	const gridData& grid = p.grid[level];
	const int gSize = grid.resDecrease == 1 ? 0 : grid.resDecrease;
	const gridData& child = hasChild(p, level) ? p.grid[level + 1] : grid;

	int x = threadIdx.x + blockDim.x * blockIdx.x + gSize;
	int y = threadIdx.y + blockDim.y * blockIdx.y;
	int z = int(ceilf(float(blockIdx.z) * grid.invBlockSpreadDepth)) + gSize; // Get z index from spread and block index on z dimension.
	int curZ = z;
	int idx = grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset;
	constexpr boundsEnv bounds = BOUNDSAPPLYA;

	bool valid = true;
	bool inside = true;
	if (x >= grid.sizeX - gSize || y >= grid.sizeY || z >= grid.sizeZ - gSize) inside = false;
	else if (idx < grid.idxOffset) valid = false; 

	if (!valid || !inside) idx = grid.idxOffset; // Set idx to default if invalid

	Neigh currentNeigh = neigh[idx];

	float forward = 0.0f;
	float current = 0.0f;
	float backward = 0.0f;

	// Only start filling if current idx is valid and inside
	if (valid && inside)
	{
		if (Neigh::has(currentNeigh.getTypeBackward(), CHILD)) current = getChildValue(child, density, neigh, x, y, z - 1);
		else current = fillNeighbourData(currentNeigh.getOutsideBackward(), currentNeigh.getTypeBackward(), bounds, density, idx, getAdjustedOffsetZ(p, level, x, y, z, idx, true), p.totalSize, 1.0f);
		if (Neigh::has(currentNeigh.getTypeCurrent(), GROUND)) fillDataBoundCon(bounds.ground, forward, density[idx], 1.0f);// Fill forward if at ground
		else forward = density[idx];
	}

	for (; z < fminf(grid.sizeZ - gSize, ceilf(float(blockIdx.z + 1) * grid.invBlockSpreadDepth)) + gSize; z++)
	{
		const bool prevValid = valid;
		if (curZ != z)
		{
			// Early birds can wait
			__syncthreads();

			if (inside) idx = grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset;
			if (idx < grid.idxOffset) valid = false, idx = grid.idxOffset;
			else valid = true;
			currentNeigh = neigh[idx];
			curZ = z;
		}

		if (inside && valid)
		{
			// If prev was not valid, we need to set values from scratch
			if (!prevValid)
			{
				if (Neigh::has(currentNeigh.getTypeCurrent(), GROUND)) fillDataBoundCon(bounds.ground, current, density[idx], 1.0f);// Fill forward if at ground
				else current = density[idx];
				if (Neigh::has(currentNeigh.getTypeBackward(), CHILD)) backward = getChildValue(child, density, neigh, x, y, z - 1);
				else backward = fillNeighbourData(currentNeigh.getOutsideBackward(), currentNeigh.getTypeBackward(), bounds, density, idx, getAdjustedOffsetZ(p, level, x, y, z, idx, true), p.totalSize, 1.0f);
			}
			else
			{
				current = forward;
				backward = current;
			}
			if (Neigh::has(currentNeigh.getTypeForward(), CHILD)) forward = getChildValue(child, density, neigh, x, y, z + 1);
			else forward = fillNeighbourData(currentNeigh.getOutsideForward(), currentNeigh.getTypeForward(), bounds, density, idx, getAdjustedOffsetZ(p, level, x, y, z, idx), p.totalSize, 1.0f);

			fillSharedNeigh(p, level, currentNeigh, neigh, sharedBlock, density, (defDens ? defDens[y] : 0.0f), idx, x, y, z, bounds);
		}
		__syncthreads();

		// We do not return, since we still need to fill data
		if (!valid || !inside || isGroundGPU(grid, GHeight, x, y, z)) continue;

		float l = 0.0f, r = 0.0f, d = 0.0f, u = 0.0f, f = 0.0f, b = 0.0f;

		//Fill matrix A	
		A[idx].x = 0;
		A[idx].y = 0;
		A[idx].z = 0;
		A[idx].w = 0;

		r = sharedBlock[idxsData + 1];
		l = sharedBlock[idxsData - 1];
		u = sharedBlock[idxsData + sharedBlockWidth];
		d = sharedBlock[idxsData - sharedBlockWidth];
		f = forward;
		b = backward;

		//Calculate harmonic mean: https://en.wikipedia.org/wiki/Harmonic_mean
		//Also normalizing (1.225 / answer) to make sure values don't reach below 1.0f (if so, it would crash)
		//Using max for if density > 1.225, and the -  is to make values negative.
		r = r == 0.0f ? 0.0f : -fmaxf(1.0f, 1.225f / (2.0f / (1.0f / current + 1.0f / r)));
		l = l == 0.0f ? 0.0f : -fmaxf(1.0f, 1.225f / (2.0f / (1.0f / current + 1.0f / l)));
		u = u == 0.0f ? 0.0f : -fmaxf(1.0f, 1.225f / (2.0f / (1.0f / current + 1.0f / u)));
		d = d == 0.0f ? 0.0f : -fmaxf(1.0f, 1.225f / (2.0f / (1.0f / current + 1.0f / d)));
		f = f == 0.0f ? 0.0f : -fmaxf(1.0f, 1.225f / (2.0f / (1.0f / current + 1.0f / f)));
		b = b == 0.0f ? 0.0f : -fmaxf(1.0f, 1.225f / (2.0f / (1.0f / current + 1.0f / b)));
		
		//if (((!currentNeigh.getOutsideLeft() && currentNeigh.getTypeLeft() == SKY))) l = -1.0f;
		//if (((!currentNeigh.getOutsideDown() && currentNeigh.getTypeDown() == SKY))) d = -1.0f;
		//if (((!currentNeigh.getOutsideBackward() && currentNeigh.getTypeBackward() == SKY))) b = -1.0f;
		//if (((!currentNeigh.getOutsideRight() && currentNeigh.getTypeRight() == SKY))) r = -1.0f;
		//if (((!currentNeigh.getOutsideUp() && currentNeigh.getTypeUp() == SKY))) u = -1.0f;
		//if (((!currentNeigh.getOutsideForward() && currentNeigh.getTypeForward() == SKY))) f = -1.0f;


		//Set positive directions for A matrix
		if (valid) A[idx].x = r;
		if (valid) A[idx].y = u;
		if (valid) A[idx].z = f;
		//Using - because calculated density is already set to be negative, so this makes positive
		if (valid) A[idx].w -= r;
		if (valid) A[idx].w -= l;
		if (valid) A[idx].w -= u;
		if (valid) A[idx].w -= d;
		if (valid) A[idx].w -= f;
		if (valid) A[idx].w -= b;

		//if (A[idx].w < 6) printf("x %i, y %i, z %i, A.x %f, A.y %f, A.z %f, A.w %f\n", x, y, z, A[idx].x, A[idx].y, A[idx].z, A[idx].w);
	}
}

__global__ void initPrecon(const gridTable p, int level, const int* GHeight, float* precon, const float4* A)
{
	const gridData& grid = p.grid[level];
	const int gSize = grid.resDecrease == 1 ? 0 : grid.resDecrease;

	int x = threadIdx.x + blockDim.x * blockIdx.x + gSize;
	int y = threadIdx.y + blockDim.y * blockIdx.y;
	int z = int(ceilf(float(blockIdx.z) * grid.invBlockSpreadDepth)) + gSize; // Get z index from spread and block index on z dimension.

	if (x >= grid.sizeX - gSize || y >= grid.sizeY || z >= grid.sizeZ - gSize) return;

	for (; z < fminf(grid.sizeZ - gSize, ceilf(float(blockIdx.z + 1) * grid.invBlockSpreadDepth)) + gSize; z++)
	{
		int idx = grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset;
		if (idx < grid.idxOffset) continue;

		precon[idx] = 0.0f;

		if (isGroundGPU(grid, GHeight, x, y, z)) continue;

		precon[idx] = A[idx].w == 0.0f ? 1.0f : 1.0f / A[idx].w;
	}

	//const float Tune = 0.97f;
	//
	////TODO: for 3D, look at formula 4.34	
	//int Aminxx = tX == 0 ? 0 : -1;//A[idx - 1].x; //Minus X looking at x
	//int Aminxy = tX == 0 ? 0 : -1;//A[idx - 1].y; //Minus X looking at y
	//int Aminyy = tY == 0 ? 0 : -1;//A[idx - parent.sizeX].y;	//Minus Y looking at y
	//int Aminyx = tY == 0 ? 0 : -1;//A[idx - parent.sizeX].x;	//Minus Y looking at x

	////This does not have effect due to precon calculated in parrallel. 
	//const float Preconi = 0.0f;//tX == 0 ? precon[idx] : precon[idx - 1];
	//const float Preconj = 0.0f;//tY == 0 ? precon[idx] : precon[idx - parent.sizeX];
	//const float e = A[idx].z
	//	- (Aminxx * Preconi) * (Aminxx * Preconi)
	//	- (Aminyy * Preconj) * (Aminyy * Preconj)
	//	- Tune * (
	//		Aminxx * Aminxy * (Preconi * Preconi) +
	//		Aminyy * Aminyx * (Preconj * Preconj));
	//precon[idx] = (1 / sqrtf(e + 1e-30f)); //Prevent division by 0 using small number;
}

// Calculate the offset of the child from the center of the parent
__device__ __forceinline__ float childOffsetRZ(int j, int res, bool onFace)
{
	return onFace ? float(j + 1 - res) / res : (float(j) + 0.5f) / res - 0.5f;
}

// Limit between 2 different values, a and b are differences between current value - previous and next value - current value
__device__ inline float slopeLimiter(const float a, const float b)
{
	if (a * b <= 0.0f) return 0.0f; // If at current peak, trust no side and flat it
	float m = fmin(0.5f * fabsf(a + b), 2.0f * fminf(fabsf(a), fabsf(b))); // Take the smallest of 3 values
	return copysignf(m, a);
}

__global__ void updateRelaxZone(const gridTable p, int level, float* data, const float* defValue, const Neigh* neigh, const boundsEnv bounds, direction windDir)
{
	// Based on https://gmd.copernicus.org/articles/15/7153/2022/#Ch1.S2.SS2.SSS1
	// Updates ghost cells of current child

	extern __shared__ float sharedBlock[]; // Dynamic shared data
	const int sharedBlockWidth = blockDim.x + 2;
	int idxsData = threadIdx.x + 1 + (threadIdx.y + 1) * sharedBlockWidth;

	const gridData& grid = p.grid[level];
	if (!hasChild(p, level)) return; // No child means no relaxation zone to update
	const gridData& child = p.grid[level + 1];
	int gSize = grid.resDecrease == 1 ? 0 : grid.resDecrease; // Ghost cell size
	int x = threadIdx.x + blockDim.x * blockIdx.x + gSize;
	int y = threadIdx.y + blockDim.y * blockIdx.y;
	int z = int(ceilf(float(blockIdx.z) * grid.invBlockSpreadDepth)) + gSize; // Get z index from spread and block index on z dimension.
	int prevZ = z;
	bool valid = true;
	bool inside = true;

	// If outside the grid or inside the child, be invalid
	if (x >= grid.sizeX - gSize || y >= grid.sizeY || z >= grid.sizeZ - gSize) inside = false;

	// Set up wind direction so its more easily accessible
	// Basically set left to be right, back to be forward and down to be up, since for the velocity its the same
	windDir = windDir == NONE ? NONE : (windDir == LEFT ? RIGHT : (windDir == BACKWARD ? FORWARD : (windDir == DOWN ? UP : windDir)));

	int idx = inside ? grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset : grid.idxOffset;
	if (idx < grid.idxOffset) valid = false, idx = grid.idxOffset;

	Neigh curNeigh = neigh[idx];
	float defaultValue = defValue && inside ? defValue[y + grid.idxOffsetY] : 0.0f;
	float curValue = data[idx];
	// Already set forward and current to the position where they can get easily swapped in the for loop
	float forward = 0.0f;
	float current = 0.0f;
	float backward = 0.0f;
	if (valid && inside)
	{
		if (Neigh::has(curNeigh.getTypeBackward(), CHILD)) current = windDir != NONE ? getChildValueWind(child, data, neigh, x, y, z - 1, windDir) : getChildValue(child, data, neigh, x, y, z - 1);
		else current = fillNeighbourData(curNeigh.getOutsideBackward(), curNeigh.getTypeBackward(), bounds, data, idx, getAdjustedOffsetZ(p, level, x, y, z, idx, true), p.totalSize, defaultValue);
		if (Neigh::has(curNeigh.getTypeCurrent(), GROUND)) fillDataBoundCon(bounds.ground, forward, curValue, defaultValue);// Fill forward if at ground
		else forward = curValue;
	}

	// Basically we will calculate the slope for each dimension, multiply that by the distance
	// And use that result to add (or subtract) from the parent cell. 
	float3 slope;
	float3 dist;
	float3 startPoint;



	for (; z < fminf(grid.sizeZ - gSize, ceilf(float(blockIdx.z + 1) * grid.invBlockSpreadDepth)) + gSize; z++)
	{
		bool prevValid = valid;
		if (z != prevZ && inside)
		{
			if (inside) idx = grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset;
			if (idx < grid.idxOffset) valid = false;
			else
			{
				valid = true;
				curNeigh = neigh[idx];
				curValue = data[idx];
			}
			prevZ = z;
		}

		if (valid && inside)
		{
			// Only start filling if current idx is valid and inside
			if (!prevValid)
			{
				if (Neigh::has(curNeigh.getTypeCurrent(), GROUND)) fillDataBoundCon(bounds.ground, current, curValue, defaultValue);// Fill forward if at ground
				else current = curValue;
				if (Neigh::has(curNeigh.getTypeBackward(), CHILD)) backward = windDir != NONE ? getChildValueWind(child, data, neigh, x, y, z - 1, windDir) : getChildValue(child, data, neigh, x, y, z - 1);
				else backward = fillNeighbourData(curNeigh.getOutsideBackward(), curNeigh.getTypeBackward(), bounds, data, idx, getAdjustedOffsetZ(p, level, x, y, z, idx, true), p.totalSize, defaultValue);
			}
			else
			{
				backward = current;
				current = forward;
			}
			if (Neigh::has(curNeigh.getTypeForward(), CHILD)) forward = windDir != NONE ? getChildValueWind(child, data, neigh, x, y, z + 1, windDir) : getChildValue(child, data, neigh, x, y, z + 1);
			else forward = fillNeighbourData(curNeigh.getOutsideForward(), curNeigh.getTypeForward(), bounds, data, idx, getAdjustedOffsetZ(p, level, x, y, z, idx), p.totalSize, defaultValue);

			fillSharedNeigh(p, level, curNeigh, neigh, sharedBlock, data, defaultValue, idx, x, y, z, bounds, windDir);
		}
		__syncthreads();

		// Return if not valid OR we are NOT overlapping with the ghost cells
		if (!valid || !inside || !isInChildOverlap(child, x, z)) continue;

		// Important for the limiter
		float PMax = fmaxf(sharedBlock[idxsData + 1], fmaxf(sharedBlock[idxsData - 1], fmaxf(sharedBlock[idxsData + sharedBlockWidth], fmaxf(sharedBlock[idxsData - sharedBlockWidth], fmaxf(forward, fmaxf(backward, curValue)))))) * 1.05f;
		float PMin = fminf(sharedBlock[idxsData + 1], fminf(sharedBlock[idxsData - 1], fminf(sharedBlock[idxsData + sharedBlockWidth], fminf(sharedBlock[idxsData - sharedBlockWidth], fminf(forward, fminf(backward, curValue)))))) / 1.05f;

		// Get current data to calculate slope and starting point for distance
		slope.x = slopeLimiter(current - sharedBlock[idxsData - 1], sharedBlock[idxsData + 1] - current) / (grid.voxelSize * 2.0f);
		slope.y = slopeLimiter(current - sharedBlock[idxsData - sharedBlockWidth], sharedBlock[idxsData + sharedBlockWidth] - current) / (grid.voxelSize * 2.0f);
		slope.z = slopeLimiter(current - backward, forward - current) / (grid.voxelSize * 2.0f);
		//if (y == 0) printf("level: %i, x %i y %i z %i, slopeX %f, Y %f, Z %f, curValue: %f, current %f, left %f, right %f, down %f, up %f, is Ground %i, defValue %f\n", level, x, y, z, slope.x, slope.y, slope.z, curValue, current, sharedBlock[idxsData - 1], sharedBlock[idxsData + 1], sharedBlock[idxsData - sharedBlockWidth], sharedBlock[idxsData + sharedBlockWidth], int(Neigh::has(curNeigh.getTypeCurrent(), GROUND)), defValue);

		// If using wind, the startPoint offset differs based on child direction and wind direction
		if (windDir != NONE)
		{
			direction childDir = NONE;
			if (Neigh::has(curNeigh.getTypeRight(), CHILD)) childDir = RIGHT;
			else if (Neigh::has(curNeigh.getTypeLeft(), CHILD)) childDir = LEFT;
			else if (Neigh::has(curNeigh.getTypeForward(), CHILD)) childDir = FORWARD;
			else if (Neigh::has(curNeigh.getTypeBackward(), CHILD)) childDir = BACKWARD;

			// Check if the wind direction is the same as the direction the child is, this influences the starting point
			bool isSameAxis = windDir == childDir || ((windDir == RIGHT && (childDir == RIGHT || childDir == LEFT)) ||
				(windDir == FORWARD && (childDir == FORWARD || childDir == BACKWARD)));

			float smallOffset = isSameAxis ? 0.0f : float(child.resDecrease) / 2.0f;
			float3 pointSmall = make_float3(0.0f, 0.0f, 0.0f);
			float3 pointBig = make_float3(0.0f, 0.0f, 0.0f);

			// Basically set the small point (average of all child cells) and the big point (offset of parent cell from the middle).
			switch (childDir)
			{
			case LEFT:		pointSmall = isSameAxis ? make_float3(-0.5f, 0.0f, 0.0f) : (windDir == FORWARD ? make_float3(-0.5f - smallOffset, 0.0f, smallOffset) : make_float3(-0.5f - smallOffset, smallOffset, 0.0f));
							pointBig = isSameAxis ? make_float3(1.5f, 0.0f, 0.0f) : (windDir == FORWARD ? make_float3(1.0f, 0.0f, 0.5f) : make_float3(1.0f, 0.5f, 0.0f)); break;
			case RIGHT:		pointSmall = isSameAxis ? make_float3(0.5f + smallOffset, 0.0f, 0.0f) : (windDir == FORWARD ? make_float3(0.5f + smallOffset, 0.0f, smallOffset) : make_float3(0.5f + smallOffset, smallOffset, 0.0f));
							pointBig = isSameAxis ? make_float3(-0.5f, 0.0f, 0.0f) : (windDir == FORWARD ? make_float3(-1.0f, 0.0f, 0.5f) : make_float3(-1.0f, 0.5f, 0.0f)); break;
			case FORWARD:	pointSmall = isSameAxis ? make_float3(0.0f, 0.0f, 0.5f + smallOffset) : (windDir == RIGHT ? make_float3(smallOffset, 0.0f, 0.5f + smallOffset) : make_float3(0.0f, smallOffset, 0.5f + smallOffset));
							pointBig = isSameAxis ? make_float3(0.0f, 0.0f, -0.5f) : (windDir == RIGHT ? make_float3(0.5f, 0.0f, -1.0f) : make_float3(0.0f, 0.5f, 1.0f)); break;
			case BACKWARD:	pointSmall = isSameAxis ? make_float3(0.0f, 0.0f, -0.5f) : (windDir == RIGHT ? make_float3(smallOffset, 0.0f, -0.5f - smallOffset) : make_float3(0.0f, smallOffset, -0.5f - smallOffset));
							pointBig = isSameAxis ? make_float3(0.0f, 0.0f, 1.5f) : (windDir == RIGHT ? make_float3(0.5f, 0.0f, 1.0f) : make_float3(0.0f, 0.5f, 1.0f)); break;
			case NONE:		startPoint = windDir == RIGHT ? make_float3(0.5f, 0.0f, 0.0f) : (windDir == FORWARD ? make_float3(0.0f, 0.0f, 0.5f) : make_float3(0.0f, 0.5f, 0.0f)); break;
			default: break;
			}

			if (childDir != NONE) startPoint = (pointSmall + pointBig) / 2;

			// Now grab the average of all 3 dimensions to get the correct point of reference to calculate distance
			switch (windDir)
			{
			case RIGHT: startPoint = (startPoint + make_float3(0.5f, 0.0f, 0.0f) * 2.0f) / 3.0f; break;
			case UP:  startPoint = (startPoint + make_float3(0.0f, 0.5f, 0.0f) * 2.0f) / 3.0f; break;
			case FORWARD:  startPoint = (startPoint + make_float3(0.0f, 0.0f, 0.5f) * 2.0f) / 3.0f; break;
			default: break;
			}
		}
		else startPoint = make_float3(0.0f, 0.0f, 0.0f); // If using default values, starting distance is just in the middle

		// Now we can check for each ghost cells the distance, and apply difference
		int cX = x, cY = y, cZ = z;
		getCoordChild(child, cX, cY, cZ);

		// Loop over all ghost cell children
		for (int nZ = cZ; nZ < cZ + child.resDecrease; nZ++)
		{
			for (int nY = cY; nY < cY + child.resDecrease; nY++)
			{
				for (int nX = cX; nX < cX + child.resDecrease; nX++)
				{
					const int idxChild = child.indices[getIdx(child, nX, nY, nZ)] + child.idxOffset; // Should be valid
					if (idxChild < child.idxOffset) printf("KernelSky.cu | updateRelaxZone(): Something is wrong, are we not indexing the ghost cells?\n"); // TODO: temporarily.
					const float3 pos = make_float3(childOffsetRZ(nX - cX, child.resDecrease, windDir != NONE), childOffsetRZ(nY - cY, child.resDecrease, windDir != NONE), childOffsetRZ(nZ - cZ, child.resDecrease, windDir != NONE));
					dist = (pos - startPoint) * grid.voxelSize;
					// Now that we have our slope and distance, we can finally calculate the correct value this child should have
					float newValue = current + dist.x * slope.x + dist.y * slope.y + dist.z * slope.z;
					
					//if (y == 0) printf("level: %i, x %i y %i z %i, slopeX %f, Y %f, Z %f, For %f, Back %f, Cur %f,  newVal %f, PMIN %f, PMAX %f typeUp: %i, Idx: %i, offsetLeft: %i\n", level, nX, nY, nZ, slope.x, slope.y, slope.z, forward, backward, curValue, newValue, PMin, PMax, curNeigh.getTypeUp(), idx, -getAdjustedOffsetX(p, level, z));

					newValue = clampf(newValue, PMin, PMax); // Make sure the value is limited
					data[idxChild] = newValue; 
				}
			}
		}
	}
}

__global__ void updateRelaxZoneGround(const gridTable p, int level, float* data, const float defaultValue, const boundCon bounds)
{
	//TODO: temperature does not use default value

	// Based on https://gmd.copernicus.org/articles/15/7153/2022/#Ch1.S2.SS2.SSS1
	// Updates ghost cells of current child

	extern __shared__ float sharedBlock[]; // Dynamic shared data
	const int sharedBlockWidth = blockDim.x + 2;
	int idxsData = threadIdx.x + 1 + (threadIdx.z + 1) * sharedBlockWidth;

	const gridData& grid = p.grid[level];
	if (!hasChild(p, level)) return; // No child means no relaxation zone to update
	const gridData& child = p.grid[level + 1];
	int gSize = grid.resDecrease == 1 ? 0 : grid.resDecrease; // Ghost cell size
	int x = threadIdx.x + blockDim.x * blockIdx.x + gSize;
	int z = threadIdx.z + blockDim.z * blockIdx.z + gSize;
	bool valid = true;
	bool inside = true;

	// If outside the grid or inside the child, be invalid
	if (x >= grid.sizeX - gSize || z >= grid.sizeZ - gSize) inside = false;

	for (; z < fminf(grid.sizeZ - gSize, ceilf(float(blockIdx.z + 1) * grid.invBlockSpreadDepth)); z++)
	{
		int idx = inside ? grid.indicesGround[x + z * grid.sizeX] + grid.idxOffsetGround : grid.idxOffsetGround;
		if (idx < grid.idxOffsetGround) idx = grid.idxOffsetGround, valid = false;
		else valid = true;
		float curValue = data[idx];

		// Fill shared block ourself
		if (valid && inside) fillSharedNeighGround(p, level, sharedBlock, data, defaultValue, idx, x, z, bounds);

		__syncthreads();

		// If not valid OR we are not over a ghost cell, return.
		if (!valid || !inside || !isInChildOverlap(child, x, z)) continue;

		// Basically we will calculate the slope for each dimension, multiply that by the distance
		// And use that result to add (or subtract) from the parent cell. 
		float2 slope; // y == z
		float2 dist;
		// Important for the limiter
		float PMax = fmaxf(sharedBlock[idxsData + 1], fmaxf(sharedBlock[idxsData - 1], fmaxf(sharedBlock[idxsData + sharedBlockWidth], fmaxf(sharedBlock[idxsData - sharedBlockWidth], curValue))));
		float PMin = fminf(sharedBlock[idxsData + 1], fminf(sharedBlock[idxsData - 1], fminf(sharedBlock[idxsData + sharedBlockWidth], fminf(sharedBlock[idxsData - sharedBlockWidth], curValue))));
		PMax += PMax / 100 * 5; // Add 5%
		PMin -= PMin / 100 * 5; // Remove 5%

		// Get current data to calculate slope and starting point for distance
		slope.x = slopeLimiter(curValue - sharedBlock[idxsData - 1], sharedBlock[idxsData + 1] - curValue) / (grid.voxelSize * 2.0f);
		slope.y = slopeLimiter(curValue - sharedBlock[idxsData - sharedBlockWidth], sharedBlock[idxsData + sharedBlockWidth] - curValue) / (grid.voxelSize * 2.0f);


		// Now we can check for each ghost cells the distance, and apply difference
		int cX = x, cZ = z;
		getCoordChildGround(child, cX, cZ);

		// Loop over all ghost cell children
		for (int nZ = cZ; nZ < cZ + child.resDecrease; nZ++)
		{
			for (int nX = cX; nX < cX + child.resDecrease; nX++)
			{
				const int idxChild = child.indicesGround[nX + nZ * child.sizeX] + child.idxOffsetGround; // Should be valid
				if (idxChild < child.idxOffsetGround) printf("KernelSky.cu | updateRelaxZoneGround(): Something is wrong, are we not indexing the ghost cells?\n"); // TODO: temporarily.
				const float2 pos = make_float2(childOffsetRZ(nX - cX, child.resDecrease, false), childOffsetRZ(nZ - cZ, child.resDecrease, false));
				dist = pos * grid.voxelSize;
				// Now that we have our slope and distance, we can finally calculate the correct value this child should have
				float newValue = curValue + dist.x * slope.x + dist.y * slope.y;
				newValue = clampf(newValue, PMin, PMax); // Make sure the value is limited
				data[idxChild] = newValue;
			}
		}
	}
}

__global__ void initDensity(const gridTable p, int level, const int* GHeight, float* densityAir, const float* potTemp, const float* pressures, const float* Qv, const float* groundP)
{
	const gridData& grid = p.grid[level];
	int gSize = grid.resDecrease == 1 ? 0 : grid.resDecrease; // Ghost cell size
	int x = threadIdx.x + blockDim.x * blockIdx.x + gSize;
	int y = threadIdx.y + blockDim.y * blockIdx.y;
	int z = int(ceilf(float(blockIdx.z) * grid.invBlockSpreadDepth)) + gSize; // Get z index from spread and block index on z dimension.
	
	if (x >= grid.sizeX - gSize || y >= grid.sizeY || z >= grid.sizeZ - gSize) return; // Able to return due to no syncing

	for (; z < fminf(grid.sizeZ - gSize, ceilf(float(blockIdx.z + 1) * grid.invBlockSpreadDepth)) + gSize; z++)
	{
		if (!isGroundGPU(grid, GHeight, x, y, z))
		{
			int idxG = grid.indicesGround[x + z * grid.sizeX] + grid.idxOffsetGround;
			if (idxG < grid.idxOffsetGround) continue;
			int idx = grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset;

			const float T = float(potTemp[idx]) * glm::pow(pressures[idx] / groundP[idxG], Constants::Rsd / Constants::Cpd);
			const float Tv = T * (0.608f * Qv[idx] + 1);
			const float density = pressures[idx] * 100 / (Constants::Rsd * Tv); //Convert Pha to Pa

			densityAir[idx] = density;
		}
	}
}

__global__ void calculateNewPressure(const gridTable p, int level, const int* GHeight, float* pressureEnv, const float* densityAir, const float* potTemp, const float* Qv, const float* GPressure)
{
	const gridData& grid = p.grid[level];
	int gSize = grid.resDecrease == 1 ? 0 : grid.resDecrease; // Ghost cell size
	int x = threadIdx.x + blockDim.x * blockIdx.x + gSize;
	int y = threadIdx.y + blockDim.y * blockIdx.y;
	int z = int(ceilf(float(blockIdx.z) * grid.invBlockSpreadDepth)) + gSize; // Get z index from spread and block index on z dimension.

	if (x >= grid.sizeX - gSize || y >= grid.sizeY || z >= grid.sizeZ - gSize) return; // Able to return due to no syncing

	for (; z < fminf(grid.sizeZ - gSize, ceilf(float(blockIdx.z + 1) * grid.invBlockSpreadDepth)) + gSize; z++)
	{
		if (!isGroundGPU(grid, GHeight, x, y, z))
		{
			const int idxG = grid.indicesGround[x + z * grid.sizeX] + grid.idxOffsetGround;
			if (idxG < grid.idxOffsetGround) continue;
			const int idx = grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset;

			//Yes, we use pressure to first calculate T and then calculate pressure, it is double sided but how else?
			const float T = float(potTemp[idx]) * glm::pow(pressureEnv[idx] / GPressure[idxG], Constants::Rsd / Constants::Cpd);
			const float Tv = T * (0.608f * Qv[idx] + 1);
			pressureEnv[idx] = densityAir[idx] * Constants::Rsd * Tv / 100.0f;
		}
	}
}

__global__ void applyBrushGPU(gridTable p, int level, const int* GHeight, float* array, float* array2, float* array3, int* groundGridStor, bool* changedGround, parameter paramType, const float brushSize, const int3 position,
	const float brushSmoothness, const float brushIntensity, const float applyValue, const float3 valueDir, const bool groundErase, const float dt)
{
	//Thread
	const gridData& parent = p.grid[level];
	const int x = threadIdx.x;
	const int y = blockIdx.x;

	if (x >= parent.sizeX || y >= parent.sizeY) return; // Able to return due to no syncing

	for (int z = 0; z < parent.sizeZ; z++)
	{

		const int brushOffset = int(ceilf(brushSize));
		//Local X and Y (is offset half to the bottom left)
		const int lX = x - brushOffset;
		const int lY = y - brushOffset;
		const int lZ = z - brushOffset;

		//Including mouse and correct brush offset
		const int mX = x + position.x - brushOffset;
		const int mY = y + position.y - brushOffset;
		const int mZ = z + position.z - brushOffset;
		const int mIdx = getIdx(parent, mX, mY, mZ);

		if (mX >= parent.sizeX || mY >= parent.sizeY || mZ > parent.sizeZ || mX < 0 || mY < 0 || mZ < 0) continue;

		//Can't brush the ground
		if (paramType != PGROUND && mY <= GHeight[mX + mZ * parent.sizeX]) continue;

		//Distance check
		const float eX = lX;
		const float eY = lY;
		const float eZ = lZ;
		const float distance = eX * eX + eY * eY + eZ * eZ; //This works since we determine from 0.
		const float radius = brushSize * brushSize;
		if (distance <= radius) //Within range
		{
			//Based on distance, smoothness and intensity, add value.
			//Distance
			float value1 = -(distance / radius - 1);

			//Smoothness (For now just a simple squared)
			value1 = glm::pow(value1, brushSmoothness);

			//Intensity
			value1 *= dt * brushIntensity * applyValue;

			//For directional value
			float value2 = 0.0f;
			float value3 = 0.0f;
			if (paramType == 7)
			{
				value3 = value1 * valueDir.z;
				value2 = value1 * valueDir.y;
				value1 *= valueDir.x;
			}

			//Apply
			if (paramType == PGROUND) //For ground
			{
				const bool groundChanged = setGround(parent, GHeight, groundGridStor, mX, mY, mZ, groundErase);
				if (groundChanged) *changedGround = groundChanged; //We don;t want to set back to false, if ever set, it is that.
			}
			else if (paramType == WINDX || paramType == WINDY || paramType == WINDZ) //For wind
			{
				array[mIdx] += value1;
				array2[mIdx] += value2;
				array3[mIdx] += value3;
			}
			else
			{
				array[mIdx] += value1;
			}
		}
	}
}

__global__ void applySelectionGPU(gridTable p, int level, const int* GHeight, float* array, float* array2, float* array3, int* groundGridStor, bool* changedGround, parameter paramType, const int3 minPos, const int3 maxPos, const float applyValue, const float3 valueDir, const bool groundErase)
{
	const gridData& parent = p.grid[level];
	const int x = threadIdx.x;
	const int y = blockIdx.x;

	if (x >= parent.sizeX || y >= parent.sizeY) return; // Able to return due to no syncing

	for (int z = minPos.z; z <= maxPos.z; z++)
	{
		//Add offset to the thread
		const int mX = x + minPos.x;
		const int mY = y + minPos.y;
		const int mZ = z;
		const int mIdx = getIdx(parent, mX, mY, mZ);

		if (mX >= parent.sizeX || mY >= parent.sizeY || mZ > parent.sizeZ || mX < 0 || mY < 0 || mZ < 0) continue;
		//Can't brush the ground
		if (paramType != PGROUND && mY <= GHeight[mX + mZ * parent.sizeX]) continue;

		//For directional value
		float value1 = applyValue;
		float value2 = 0.0f;
		float value3 = 0.0f;
		if (paramType == 7)
		{
			value3 = value1 * valueDir.z;
			value2 = value1 * valueDir.y;
			value1 *= valueDir.x;
		}

		//Apply
		if (paramType == PGROUND) //For ground
		{
			const bool groundChanged = setGround(parent, GHeight, groundGridStor, mX, mY, mZ, groundErase);
			if (groundChanged) *changedGround = groundChanged; //We don;t want to set back to false, if ever set, it is that.
		}
		else if (paramType == WINDX || paramType == WINDY || paramType == WINDZ) //For wind
		{
			array[mIdx] = value1;
			array2[mIdx] = value2;
			array3[mIdx] = value3;
		}
		else
		{
			array[mIdx] = value1;
		}
	}
}

__device__ bool setGround(const gridData& p, const int* GHeight, int* groundHeight, const int x, const int y, const int z, const bool eraseGround)
{
	if (isOutside(p, x, y, z)) return false;

	if (eraseGround && y <= GHeight[x + z * p.sizeX])
	{
		int oldVal = atomicMin(&groundHeight[x + z * p.sizeX], y);
		return true;
	}
	else if (!eraseGround && y > GHeight[x + z * p.sizeX])
	{
		int oldVal = atomicMax(&groundHeight[x + z * p.sizeX], y);
		return true;
	}
	return false;
}

__global__ void compareAndResetValuesOutGround(gridTable p, int level, const int* oldGroundHeight, const int* newGroundHeight, const float* isentropicTemp, const float* isentropicVap,
	float* Qv, float* Qw, float* Qc, float* Qr, float* Qs, float* Qi, float* potTemp, float* velX, float* velY, float* velZ, float* pres, float* defaultPres)
{
	// Takes in the x and z axis so we work from ground upwards
	const gridData& grid = p.grid[level];
	const int gSize = grid.resDecrease == 1 ? 0 : grid.resDecrease;
	int x = threadIdx.x + blockDim.x * blockIdx.x + gSize;
	int z = threadIdx.z + blockDim.z * blockIdx.z + gSize;

	if (x >= grid.sizeX || z >= grid.sizeZ) return;

	for (; z < fminf(grid.sizeZ - gSize, ceilf(float(blockIdx.z + 1) * grid.invBlockSpreadDepth)) + gSize; z++)
	{
		const int idxG = grid.indicesGround[x + z * grid.sizeX] + grid.idxOffsetGround;
		if (idxG < grid.idxOffsetGround) continue; // In child

		// Loop in between the new and old ground height and reset all the values there
		int y = newGroundHeight[idxG] + 1;
		while (y <= oldGroundHeight[idxG])
		{
			const int idx = grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset;
			Qv[idx] = isentropicVap[y];
			Qw[idx] = 0.0f;
			Qc[idx] = 0.0f;
			Qr[idx] = 0.0f;
			Qs[idx] = 0.0f;
			Qi[idx] = 0.0f;
			potTemp[idx] = isentropicTemp[y];
			velX[idx] = 0.0f;
			velY[idx] = 0.0f;
			velZ[idx] = 0.0f;
			pres[idx] = defaultPres[y];

			y++;
		}
	}
}


//-------------------------------------HELPER-------------------------------------


__global__ void resetVelPressProj(const gridTable p, int level, const int* GHeight, const Neigh* neigh, float* velX, const float* defVelX, float* velY, float* velZ, const float* defVelZ)
{
	const gridData& grid = p.grid[level];
	const int gSize = grid.resDecrease == 1 ? 0 : grid.resDecrease;

	int x = threadIdx.x + blockDim.x * blockIdx.x + gSize;
	int y = threadIdx.y + blockDim.y * blockIdx.y;
	int z = int(ceilf(float(blockIdx.z) * grid.invBlockSpreadDepth)) + gSize;  // Get z index from spread and block index on z dimension.

	if (x >= grid.sizeX - gSize || y >= grid.sizeY || z >= grid.sizeZ - gSize) return;

	int zEnd = fminf(grid.sizeZ - gSize, ceilf(float(blockIdx.z + 1) * grid.invBlockSpreadDepth)) + gSize;
	for (; z < zEnd; z++)
	{
		if (isGroundGPU(grid, GHeight, x, y, z)) continue;

		int idx = grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset;
		if (idx < grid.idxOffset) continue;
		Neigh currentNeigh = neigh[idx];

		if (currentNeigh.getOutsideUp() || !Neigh::has(currentNeigh.getTypeUp(), SKY))
		{
			velY[idx] = 0.0f;
		}

		if (currentNeigh.getOutsideRight())
		{
			velX[idx] = defVelX[y];
		}
		if (!Neigh::has(currentNeigh.getTypeRight(), SKY))
		{
			velX[idx] = 0.0f;
		}
		if (currentNeigh.getOutsideForward())
		{
			velZ[idx] = defVelZ[y];
		}
		if (!Neigh::has(currentNeigh.getTypeForward(), SKY))
		{
			velZ[idx] = 0.0f;
		}
	}
}

__forceinline__ __device__ bool isGroundGPU(const gridData& p, const int* GHeight, const int x, const int y, const int z)
{
	int idx = p.indicesGround[x + z * p.sizeX] + p.idxOffsetGround;
	if (idx >= p.idxOffsetGround) return y <= GHeight[idx];
	return true; // Invalid so safest bet is to say its ground
}

__forceinline__ __device__ float getChildValue(const gridData& child, const float* array, const Neigh* neigh, int x, int y, int z)
{
	int cX = x, cY = y, cZ = z;
	getCoordChild(child, cX, cY, cZ);
	// Due to going from child to parent, we know for sure that x + 1, y + 1 and z + 1 are all valid
	float value = 0;
	int n = 0;
	for (int nZ = cZ; nZ < cZ + child.resDecrease; nZ++)
	{
		for (int nY = cY; nY < cY + child.resDecrease; nY++)
		{
			for (int nX = cX; nX < cX + child.resDecrease; nX++)
			{
				int idx = child.indices[getIdx(child, nX, nY, nZ)] + child.idxOffset;
				if (!Neigh::has(neigh[idx].getTypeCurrent(), GROUND))
				{
					value += array[idx];
					n++;
				}
			}
		}
	}
	return n == 0 ? 0.0f : value / n;
}

// For the A matrix, we do need a seperate kernel just for float4 values.
__forceinline__ __device__ float4 getChildValue(const gridData& child, const float4* array, const Neigh* neigh, int x, int y, int z)
{
	int cX = x, cY = y, cZ = z;
	getCoordChild(child, cX, cY, cZ);
	// Due to going from child to parent, we know for sure that x + 1, y + 1 and z + 1 are all valid
	float4 value = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
	int n = 0;
	for (int nZ = cZ; nZ < cZ + child.resDecrease; nZ++)
	{
		for (int nY = cY; nY < cY + child.resDecrease; nY++)
		{
			for (int nX = cX; nX < cX + child.resDecrease; nX++)
			{
				int idx = child.indices[getIdx(child, nX, nY, nZ)] + child.idxOffset;
				if (!Neigh::has(neigh[idx].getTypeCurrent(), GROUND))
				{
					value = value + array[idx];
					n++;
				}
			}
		}
	}
	return n == 0 ? value : value / float(n);
}


__device__ float getChildValueGround(const gridData& child, const float* array, int x, int z)
{
	int cX = x, cZ = z;
	getCoordChildGround(child, cX, cZ);
	// Due to going from child to parent, we know for sure that x + 1, y + 1 and z + 1 are all valid
	float value = 0;
	int n = 0;
	for (int nZ = cZ; nZ < cZ + child.resDecrease; nZ++)
	{
		for (int nX = cX; nX < cX + child.resDecrease; nX++)
		{
			int idx = child.indicesGround[nX + nZ * child.sizeX] + child.idxOffsetGround;
			value += array[idx];
			n++;
		}
	}
	return value / n;
}

__device__ float getChildValueGroundInt(const gridData& child, const int* array, int x, int z)
{
	int cX = x, cZ = z;
	getCoordChildGround(child, cX, cZ);
	// Due to going from child to parent, we know for sure that x + 1, y + 1 and z + 1 are all valid
	float value = 0;
	int n = 0;
	for (int nZ = cZ; nZ < cZ + child.resDecrease; nZ++)
	{
		for (int nX = cX; nX < cX + child.resDecrease; nX++)
		{
			value += float(array[child.indicesGround[x + z * child.sizeX] + child.idxOffsetGround]);
			n++;
		}
	}
	return value / float(n);
}

__device__ float getChildValueWind(const gridData& child, const float* array, const Neigh* neigh, int x, int y, int z, direction dir)
{
	int cX = x, cY = y, cZ = z;
	getCoordChild(child, cX, cY, cZ);
	int nX = cX, nY = cY, nZ = cZ;
	// Due to going from child to parent, we know for sure that x + 1, y + 1 and z + 1 are all valid

	int offset = child.resDecrease;
	// Remove or add offset if in that direction, since we just want the average of the value at the parent's FACE
	switch (dir)
	{
	case LEFT: nX += child.resDecrease; break;
	case RIGHT: offset -= child.resDecrease; break;
	case UP: offset -= child.resDecrease; break;
	case DOWN: nY += child.resDecrease; break;
	case FORWARD: offset -= child.resDecrease; break;
	case BACKWARD: nZ += child.resDecrease; break;
	default: break;
	}
	float value = 0;
	int n = 0;
	for (; nZ < cZ + child.resDecrease; nZ++)
	{
		for (; nY < cY + child.resDecrease; nY++)
		{
			for (; nX < cX + child.resDecrease; nX++)
			{
				int idx = child.indices[getIdx(child, nX, nY, nZ)] + child.idxOffset;
				if (!Neigh::has(neigh[idx].getTypeCurrent(), GROUND))
				{
					value += array[idx];
					n++;
				}
			}
		}
	}
	return n == 0 ? 0.0f : value / n;
}


__global__ void setToDefault(gridTable p, int level, const int* GHeight, float* array, const float* defaultValue)
{
	const gridData& grid = p.grid[level];
	int gSize = grid.resDecrease == 1 ? 0 : grid.resDecrease; // Ghost cell size
	int x = threadIdx.x + blockDim.x * blockIdx.x + gSize;
	int y = threadIdx.y + blockDim.y * blockIdx.y;
	int z = int(ceilf(float(blockIdx.z) * grid.invBlockSpreadDepth)) + gSize; // Get z index from spread and block index on z dimension.

	if (x >= grid.sizeX - gSize || y >= grid.sizeY || z >= grid.sizeZ - gSize) return; // Able to return due to no syncing

	for (; z < fminf(grid.sizeZ - gSize, ceilf(float(blockIdx.z + 1) * grid.invBlockSpreadDepth)) + gSize; z++)
	{
		int idx = grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset;
		if (idx < grid.idxOffset || isGroundGPU(grid, GHeight, x, y, z)) continue;
		array[idx] = defaultValue[y + grid.idxOffsetY];
	}
}


__device__ float getVelAtIdx(const gridTable& p, int level, const Neigh neigh, const boundsEnv& bounds, direction dir, const float* vel, const float customData, const int idx, const int x, const int y, const int z)
{
	// Left and Right are the same due to right being the current index, same for up/down and forward/backward.
	switch (dir)
	{
	case LEFT:
	case RIGHT:
		return (vel[idx] + fillNeighbourData(neigh.getOutsideLeft(), neigh.getTypeLeft(), bounds, vel, idx, -1, p.totalSize, customData)) * 0.5f;
	case UP:
	case DOWN:
		return (vel[idx] + fillNeighbourData(neigh.getOutsideDown(), neigh.getTypeDown(), bounds, vel, idx, -getAdjustedOffsetX(p, level, z), p.totalSize, customData)) * 0.5f;
	case FORWARD:
	case BACKWARD:
		return (vel[idx] + fillNeighbourData(neigh.getOutsideBackward(), neigh.getTypeBackward(), bounds, vel, idx, getAdjustedOffsetZ(p, level, x, y, z, idx, true), p.totalSize, customData)) * 0.5f;
	default:
		return (vel[idx] + fillNeighbourData(neigh.getOutsideBackward(), neigh.getTypeBackward(), bounds, vel, idx, getAdjustedOffsetZ(p, level, x, y, z, idx, true), p.totalSize, customData)) * 0.5f;
	}
}

__device__ __forceinline__ void fillSharedNeigh(const gridTable& p, int level, const Neigh& neigh, const Neigh* neighFull, float* sharedData, const float* data, const float customDataVal, 
												const int& idx, const int& x, const int& y, const int& z, const boundsEnv& bounds, const direction windDir)
{
	// We add offset since our halo is 18x18
	const int sharedBlockWidth = blockDim.x + 2;
	int sharedIdx = threadIdx.x + 1 + (threadIdx.y + 1) * sharedBlockWidth;
	const gridData& grid = p.grid[level];
	const int gSize = level == 0 ? 0 : grid.resDecrease;
	bool gotChild = hasChild(p, level);
	const gridData& child = gotChild ? p.grid[level + 1] : grid;

	// We can already set our current cell, if it is ground, we set our data based on our ground condition
	if (Neigh::has(neigh.getTypeCurrent(), GROUND))
	{
		switch (bounds.ground) {
		case NEUMANN:    sharedData[sharedIdx] = data[idx]; break;
		case DIRICHLET:  sharedData[sharedIdx] = 0.0f; break;
		case CUSTOM:     sharedData[sharedIdx] = customDataVal; break;
		}
	}
	else
	{
		sharedData[sharedIdx] = data[idx];
	}


	// Now we need to make sure the threads at the edges set the values of their neighbours

	const bool left = threadIdx.x == 0 || x <= gSize || Neigh::has(neigh.getTypeLeft(), CHILD);
	const bool right = threadIdx.x == blockDim.x - 1 || x >= grid.sizeX - gSize - 1 || Neigh::has(neigh.getTypeRight(), CHILD);
	const bool down = threadIdx.y == 0 || y <= 0;
	const bool up = threadIdx.y == blockDim.y - 1 || y >= grid.sizeY - 1;
	envType type;

	
	// At left side of block
	if (left)
	{
		type = neigh.getTypeLeft();
		if (gotChild && Neigh::has(type, CHILD)) sharedData[sharedIdx - 1] = windDir == NONE ? getChildValue(child, data, neighFull, x - 1, y, z) : getChildValueWind(child, data, neighFull, x - 1, y, z, windDir);
		else sharedData[sharedIdx - 1] = fillNeighbourData( neigh.getOutsideLeft(), type, bounds, data, idx, -1, p.totalSize, customDataVal);

	}
	if (right)
	{
		type = neigh.getTypeRight();
		if (gotChild && Neigh::has(type, CHILD)) sharedData[sharedIdx + 1] = windDir == NONE ? getChildValue(child, data, neighFull, x + 1, y, z) : getChildValueWind(child, data, neighFull, x + 1, y, z, windDir);
		else sharedData[sharedIdx + 1] = fillNeighbourData(neigh.getOutsideRight(), type, bounds, data, idx, 1, p.totalSize, customDataVal);
	}
	if (down)
	{
		// Can not be child, since nested grids do not care about y
		sharedData[sharedIdx - sharedBlockWidth] = fillNeighbourData(neigh.getOutsideDown(), neigh.getTypeDown(), bounds, data, idx, -getAdjustedOffsetX(p, level, z), p.totalSize, customDataVal);
	}
	if (up)
	{
		sharedData[sharedIdx + sharedBlockWidth] = fillNeighbourData(neigh.getOutsideUp(), neigh.getTypeUp(), bounds, data, idx, getAdjustedOffsetX(p, level, z), p.totalSize, customDataVal, up);
	}

	// Now to set the corners
	if (left && down)
	{
		type = neigh.getTypeLeft();
		// If to the left is child, then, to the left and down is also child. 
		if (gotChild && Neigh::has(type, CHILD)) sharedData[sharedIdx - 1 - sharedBlockWidth] = windDir == NONE ? getChildValue(child, data, neighFull, x - 1, y - 1, z) : getChildValueWind(child, data, neighFull, x - 1, y - 1, z, windDir);
		// Make sure to set outside value to true if one of the neighbours are outside
		else sharedData[sharedIdx - 1 - sharedBlockWidth] = fillNeighbourData(neigh.getOutsideDown() || neigh.getOutsideLeft(), neigh.getTypeDown(), bounds, data, idx, -1 - getAdjustedOffsetX(p, level, z), p.totalSize, customDataVal);
	}
	else if (right && down)
	{
		type = neigh.getTypeRight();
		if (gotChild && Neigh::has(type, CHILD)) sharedData[sharedIdx + 1 - sharedBlockWidth] = windDir == NONE ? getChildValue(child, data, neighFull, x + 1, y - 1, z) : getChildValueWind(child, data, neighFull, x + 1, y - 1, z, windDir);
		else sharedData[sharedIdx + 1 - sharedBlockWidth] = fillNeighbourData(neigh.getOutsideDown() || neigh.getOutsideRight(), neigh.getTypeDown(), bounds, data, idx, 1 - getAdjustedOffsetX(p, level, z), p.totalSize, customDataVal);
	}
	else if (right && up)
	{
		type = neigh.getTypeRight();
		if (gotChild && Neigh::has(type, CHILD)) sharedData[sharedIdx + 1 + sharedBlockWidth] = windDir == NONE ? getChildValue(child, data, neighFull, x + 1, y + 1, z) : getChildValueWind(child, data, neighFull, x + 1, y + 1, z, windDir);
		else sharedData[sharedIdx + 1 + sharedBlockWidth] = fillNeighbourData(neigh.getOutsideUp() || neigh.getOutsideRight(), neigh.getTypeRight(), bounds, data, idx, 1 + getAdjustedOffsetX(p, level, z), p.totalSize, customDataVal);
	}
	else if (left && up)
	{
		type = neigh.getTypeLeft();
		if (gotChild && Neigh::has(type, CHILD)) sharedData[sharedIdx - 1 + sharedBlockWidth] = windDir == NONE ? getChildValue(child, data, neighFull, x - 1, y + 1, z) : getChildValueWind(child, data, neighFull, x - 1, y + 1, z, windDir);
		else sharedData[sharedIdx - 1 + sharedBlockWidth] = fillNeighbourData(neigh.getOutsideUp() || neigh.getOutsideLeft(), neigh.getTypeLeft(), bounds, data, idx, -1 + getAdjustedOffsetX(p, level, z), p.totalSize, customDataVal);
	}
}

__device__ __forceinline__ void fillSharedNeighGround(const gridTable& p, int level, float* sharedData, const float* data, const float customData, const int& idx, const int& x, const int& z, const boundCon& bounds)
{
	// We add offset since our halo is 18x18
	const int sharedBlockWidth = blockDim.x + 2;
	int sharedIdx = threadIdx.x + 1 + (threadIdx.z + 1) * sharedBlockWidth;
	const gridData& grid = p.grid[level];
	bool gotChild = hasChild(p, level);
	const gridData& child = gotChild ? p.grid[level + 1] : grid;

	sharedData[sharedIdx] = data[idx];

	// If the cell is a child, we have to get its data, else we just use the default value
	const bool left = threadIdx.x == 0 || x == 0 || isInChild(child, x - 1, z);
	const bool right = threadIdx.x == blockDim.x - 1 || x == grid.sizeX - 1 || isInChild(child, x + 1, z);
	const bool backward = threadIdx.z == 0 || z == 0 || isInChild(child, x, z - 1);
	const bool forward = threadIdx.z == blockDim.z - 1 || z == grid.sizeZ - 1 || isInChild(child, x, z + 1);

	if (left) sharedData[sharedIdx - 1] = isInChild(child, x - 1, z) ? getChildValueGround(child, data, x - 1, z) : (x == 0 ? fillDataBoundConRet(bounds, data[idx], customData) : data[idx - 1]);
	if (right) sharedData[sharedIdx + 1] = isInChild(child, x + 1, z) ? getChildValueGround(child, data, x + 1, z) : (x == grid.sizeX - 1 ? fillDataBoundConRet(bounds, data[idx], customData) : data[idx + 1]);
	if (forward) sharedData[sharedIdx + sharedBlockWidth] = isInChild(child, x, z + 1) ? getChildValueGround(child, data, x, z + 1) : (z == 0 ? fillDataBoundConRet(bounds, data[idx], customData) : data[idx + getAdjustedOffsetGroundZ(p, level, x, z, idx)]);
	if (backward) sharedData[sharedIdx - sharedBlockWidth] = isInChild(child, x, z - 1) ? getChildValueGround(child, data, x, z - 1) : (z == grid.sizeZ - 1 ? fillDataBoundConRet(bounds, data[idx], customData) : data[idx - getAdjustedOffsetGroundZ(p, level, x, z, idx)]);

	if (left && forward) sharedData[sharedIdx - 1 + sharedBlockWidth] = isInChild(child, x - 1, z + 1) ? getChildValueGround(child, data, x - 1, z + 1) : ((x == 0 || z == grid.sizeZ - 1) ? fillDataBoundConRet(bounds, data[idx], customData) : data[idx - 1 + getAdjustedOffsetGroundZ(p, level, x, z, idx)]);
	if (right && forward) sharedData[sharedIdx + 1 + sharedBlockWidth] = isInChild(child, x + 1, z + 1) ? getChildValueGround(child, data, x + 1, z + 1) : ((x == grid.sizeX - 1 || z == grid.sizeZ - 1) ? fillDataBoundConRet(bounds, data[idx], customData) : data[idx + 1 + getAdjustedOffsetGroundZ(p, level, x, z, idx)]);
	if (left && backward) sharedData[sharedIdx - 1 - sharedBlockWidth] = isInChild(child, x - 1, z - 1) ? getChildValueGround(child, data, x - 1, z - 1) : ((x == 0 || z == 0) ? fillDataBoundConRet(bounds, data[idx], customData) : data[idx - 1 - getAdjustedOffsetGroundZ(p, level, x, z, idx)]);;
	if (right && backward) sharedData[sharedIdx + 1 - sharedBlockWidth] = isInChild(child, x + 1, z - 1) ? getChildValueGround(child, data, x + 1, z - 1) : ((x == grid.sizeX - 1 || z == 0) ? fillDataBoundConRet(bounds, data[idx], customData) : data[idx + 1 - getAdjustedOffsetGroundZ(p, level, x, z, idx)]);;
}

__device__ __forceinline__ float fillNeighbourData(const bool neighbourOutside, const envType type, const boundsEnv& condition, const float* data, const int idx, const int offset, const int maxGridSize, const float customData, bool up)
{
	if (neighbourOutside)
	{
		boundCon con = up ? condition.up : (Neigh::has(type, SKY) ? condition.sides : condition.ground);
		if (con == NEUMANN && (idx < 0 || idx >= maxGridSize))
		{
			printf("Invalid Index 1 FillNeightbourData()\n");
			return 0.0f;
		}
		switch (con) {
		case NEUMANN:    return data[idx];
		case DIRICHLET:  return 0.0f;
		case CUSTOM:     return customData;
		}
	}
	else if (Neigh::has(type, CHILD))
	{
		printf("fillNeighbourData used with neighbour being CHILD, should use fillNeighbourDataChild instead!\n");
		return 0.0f;
	}
	else
	{
		switch (type)
		{
		case SKY: case GHOST:
		{
			if ((idx + offset < 0 || idx + offset >= maxGridSize))
			{
				printf("Invalid Index 2 with offset FillNeightbourData(), %i %i %i\n", idx, offset, maxGridSize);
				return 0.0f;
			}
			return data[idx + offset]; // Make sure offset is correct and also corrected with nested grids
		}
		case GROUND:
			switch (condition.ground) {
			case NEUMANN:
			{
				if ((idx < 0 || idx >= maxGridSize))
				{
					printf("Invalid Index 3 FillNeightbourData()\n");
					return 0.0f;
				}
				return data[idx];
			}
			case DIRICHLET: return 0.0f;
			case CUSTOM:    return customData;
			}
		}
	}
	return 0.0f;
}
__device__ __forceinline__ void fillDataBoundCon(boundCon condition, float& output, const float data, const float customData)
{
	switch (condition)
	{
	case NEUMANN: output = data; break;
	case DIRICHLET: output = 0.0f; break;
	case CUSTOM: output = customData; break;
	default: break;
	}
}

__device__ __forceinline__ float fillDataBoundConRet(boundCon condition, const float data, const float customData)
{
	// This one has just a return instead of output float
	switch (condition)
	{
	case NEUMANN: return data;
	case DIRICHLET: return 0.0f;
	case CUSTOM: return customData;
	default: break;
	}
	return 0.0f;
}

__device__ __forceinline__ float getValueExtraDirShared(const gridTable& p, const int level, const Neigh* neigh, const float* data, const float* sharedData, const int idx, const int idxS, const int offset, const int offsetS, direction dir, direction windDir)
{
	bool outsideDir = false;

	switch (dir)
	{
	case LEFT: outsideDir = neigh[idx].getOutsideLeft() || Neigh::has(neigh[idx].getTypeLeft(), CHILD); break;
	case RIGHT: outsideDir = neigh[idx].getOutsideRight() || Neigh::has(neigh[idx].getTypeRight(), CHILD); break;
	case UP: outsideDir = neigh[idx].getOutsideUp() || Neigh::has(neigh[idx].getTypeUp(), CHILD); break;
	case DOWN: outsideDir = neigh[idx].getOutsideDown() || Neigh::has(neigh[idx].getTypeDown(), CHILD); break;
	default: break;
	}

	if (outsideDir)
	{
		return sharedData[idxS + 1 * offsetS];
	}
	else
	{
		outsideDir = false;
		switch (dir)
		{
		case LEFT: outsideDir = neigh[idx + 1 * offset].getOutsideLeft(); break;
		case RIGHT: outsideDir = neigh[idx + 1 * offset].getOutsideRight(); break;
		case UP: outsideDir = neigh[idx + 1 * offset].getOutsideUp(); break;
		case DOWN: outsideDir = neigh[idx + 1 * offset].getOutsideDown(); break;
		default: break;
		}

		bool safeShare = false;

		// Based on direction, check if safe to use shared data
		switch (dir)
		{
		case LEFT: safeShare = threadIdx.x > 0; break;
		case RIGHT: safeShare = threadIdx.x + 1 < blockDim.x; break;
		case UP: safeShare = threadIdx.y + 1 < blockDim.y; break;
		case DOWN: safeShare = threadIdx.y > 0; break;
		default: break;
		}

		if (outsideDir && safeShare)
		{
			return sharedData[idxS + 2 * offsetS]; // safe to access now.
		}
		else
		{
			if (safeShare)
			{
				return sharedData[idxS + 2 * offsetS]; // Still safe to use shared data
			}
			else
			{
				// Last check, we need to see if the idx would be in a child, dont care about up or down
				bool inChild = false;
				if (dir == LEFT) inChild = Neigh::has(neigh[idx + 1 * offset].getTypeLeft(), CHILD);
				else if (dir == RIGHT) inChild = Neigh::has(neigh[idx + 1 * offset].getTypeRight(), CHILD);

				if (inChild)
				{
					int x = 0, y = 0, z = 0;
					getCoord(p.grid[level], idx, x, y, z);
					return windDir == NONE ? getChildValue(p.grid[level + 1], data, neigh, x + offset, y, z) : getChildValueWind(p.grid[level + 1], data, neigh, x + offset, y, z, windDir);
				}
				else return data[idx + 2 * offset]; // We really have to access data :<
			}
		}
	}
	return 0.0f;
}

__device__ __forceinline__ float getValueExtraForwardBackward(const gridTable& p, const int level, const Neigh* neigh, const boundsEnv& bounds, const float* data, const float customData, int idx, const int x, const int y, const int z, const direction windDir, bool forward)
{
	// If next one is outside, meaning extra forward is also outside
	if (forward ? neigh[idx].getOutsideForward() : neigh[idx].getOutsideBackward())
	{
		if (forward ? Neigh::has(neigh[idx].getTypeForward(), GROUND) : Neigh::has(neigh[idx].getTypeBackward(), GROUND)) // Meaning current is ground and outside it thus marked as ground
		{
			switch (bounds.ground){
			case NEUMANN: printf("Warning: Neumann at ground is not handled correctly with forward, current and backward\n"); return 0.0f;
			case DIRICHLET: return 0.0f;
			case CUSTOM: return customData; break;
			default: break;
			}
		}
		else
		{
			switch (bounds.sides) {
			case NEUMANN: return data[idx];
			case DIRICHLET: return 0.0f;
			case CUSTOM: return customData; break;
			default: break;
			}
		}
	}
	else if (forward ? Neigh::has(neigh[idx].getTypeForward(), CHILD) : Neigh::has(neigh[idx].getTypeBackward(), CHILD))
	{
		// If the next one is a child, we return the child value, we can access it without issue since the neigh tells us there must be a child
		return windDir == NONE ? getChildValue(p.grid[level + 1], data, neigh, x, y, z + (forward ? 1 : -1)) : getChildValueWind(p.grid[level + 1], data, neigh, x, y, z + (forward ? 1 : -1), windDir);
	}
	else
	{
		idx += forward ? getAdjustedOffsetZ(p, level, x, y, z, idx) : getAdjustedOffsetZ(p, level, x, y, z, idx, true);

		// We now can safely access the next forward
		if (forward ? neigh[idx].getOutsideForward() : neigh[idx].getOutsideBackward())
		{
			if (forward ? Neigh::has(neigh[idx].getTypeForward(), GROUND) : Neigh::has(neigh[idx].getTypeBackward(), GROUND)) // Meaning current is ground and outside it thus marked as ground
			{
				switch (bounds.ground) {
				case NEUMANN: printf("Warning: Neumann at ground is not handled correctly with forward, current and backward\n"); return 0.0f;
				case DIRICHLET: return 0.0f;
				case CUSTOM: return customData; break;
				default: break;
				}
			}
			else
			{
				switch (bounds.sides) {
				case NEUMANN: return data[idx];
				case DIRICHLET: return 0.0f;
				case CUSTOM: return customData; break;
				default: break;
				}
			}
		}
		else if (forward ? Neigh::has(neigh[idx].getTypeForward(), CHILD) : Neigh::has(neigh[idx].getTypeBackward(), CHILD))
		{
			// If the next one is a child, we return the child value, we can access it without issue since the neigh tells us there must be a child
			return windDir == NONE ? getChildValue(p.grid[level + 1], data, neigh, x, y, z + (forward ? 2 : -2)) : getChildValueWind(p.grid[level + 1], data, neigh, x, y, z + (forward ? 2 : -2), windDir);
		}
		else
		{
			// Target is inside and not a child
			if (forward ? Neigh::has(neigh[idx].getTypeForward(), GROUND) : Neigh::has(neigh[idx].getTypeBackward(), GROUND))
			{
				switch (bounds.ground) {
				case NEUMANN: printf("Warning: Neumann at ground is not handled correctly with forward, current and backward\n"); return 0.0f;
				case DIRICHLET: return 0.0f;
				case CUSTOM: return customData; break;
				default: break;
				}
			}
			else
			{
				idx += forward ? getAdjustedOffsetZ(p, level, x, y, z, idx) : getAdjustedOffsetZ(p, level, x, y, z, idx, true);

				// Finally, the target is inside and not ground
				return data[idx];

				//if (z > 27 && y == 1 && x == 31) printf("x %i y: %i, z %i value: %f\n", x, y, z, value);
			}
		}
	}
	return 0.0f;
}

