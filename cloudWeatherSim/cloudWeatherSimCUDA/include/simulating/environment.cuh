#pragma once

#include "environment.hpp"
#include "config.hpp"

#include "gpu_defines.h"
#ifdef GPU_COMPILER
#include "msvc_defines.h"
#include <hip/hip_runtime.h>
#include <hip/hip_vector_types.h>
#endif

#include <glm/glm.hpp>
#include <map>

class dataClass;
struct microPhysicsParams;
struct envDebugData;
struct hipGraphExec;

class environmentGPU
{
public:

	environmentGPU(const simParams& params);
	~environmentGPU();

	// Makes space for all data, should happen before init
	void allocateData();

	// Frees all data that was allocated
	void freeData();

	void init(int level, float* potTemps, glm::vec3* velField, float* Qv, float* groundTemp, float* groundPres, float* pressures, float* smallPressure);

	// Resizes all the data, removed already allocated data
	void resize();

	void updateGPU(float dt, const float speed);

	//----------------MicroPhysics--------------

	void microPhysicsGroundGPU(const float dt, const float speed, const float irradiance);
	void microPhysicsSkyGPU(const float dt, const float speed);
	//------------------------------------------


	//-----------------Diffusing----------------

	// type: temp = 0, vapor = 1, velX = 2, velY = 3, velZ = 4, default = 5
	void diffuseGPU(float* diffuseArray, int type);
	void initDiffuseGPUGraph(float* diffuseArray, int type);
	//------------------------------------------


	//-----------------Advecting----------------

	void advectGroundWater();
	void setTempsAtGround();
	void advectPPMWGPU(float* array, const float* defaultVal, boundsEnv boundsVal, direction windDir);
	void initAdvectPPMWGPUGraph(int level, float* array, const float* defaultVal, boundsEnv boundsVal, direction windDir);
	// fallVelType: rain = 0, snow = 1, hail = 2
	void advectPrecip(float* array, const int fallVelType);
	//------------------------------------------


	//-------------Pressure Project-------------
	void pressureProject(const float dt);
	void calculatePressureProject(const float dt);
	void initPressureProjectGraph();
	//------------------------------------------


	//-------------------Other------------------

	float irridianceGPU();
	void groundCoverageFactor();
	void updateGroundTemps(const float irridiance);
	void calculateBuoyancy();
	void calculateMaxVelocity();
	void updateSubSteps(const float dt, const float speed);
	void updateRelaxationZone();
	bool isGround(int x, int y);
	float* getParamArray(parameter type);
	//------------------------------------------


	//-------------------Outside------------------

	void updateOutOfSyncGround();
	void resetGroundValues();
	void prepareBrushGPU(parameter paramType, const float brushSize, const glm::ivec3 mousePos,
		const float brushSmoothnes, const float dt, const float brushIntensity, const float applyValue, const glm::vec3 valueDir, const bool groundErase);
	void prepareSelectionGPU(parameter paramType, const glm::ivec3 minPos, const glm::ivec3 maxPos, const float applyValue, const glm::vec3 valueDir, const bool groundErase);
	void resetParameterGPU(parameter paramType);
	//------------------------------------------

	//-------------------Get/Set------------------
	
	// Gets the environment data, own responsibility to lock the next run making sure simulation will not write before done copying.
	gridDataSkyGPU& getSimulationData() { return m_middleManBuffer; }
	void getEvents(void*& simCopyReadyEvent, void*& renderCopyReadyEvent) { simCopyReadyEvent = m_simCopyReadyEvent; renderCopyReadyEvent = m_renderCopyReadyEvent; }
	void setHostData(envDebugData& outputCPUData, bool setIsenTropics);
    void setHostSettingsData(float& time, int day, float sunStrength, float longitude, bool pauseDiurnal);
	void setMicroPhysDataValues(glm::ivec3 minPos, glm::ivec3 maxPos, bool active);
    void retrieveMicroPhysResults(microPhysEnvValuesSingle& singleParamsCPU);
    void getDebugArrayValues(envDebugData& outputCPUData);
	void synchronizeSimStream();
	//gridDataSkyGPU& getEnvGridGPU() { return m_envGrid; }
	//gridDataGroundGPU& getGroundGridGPU() { return m_groundGrid; }
	//float* getIsenTropicTemp() { return m_isentropicTemp; }
	//float* getIsenTropicVapor() { return m_isentropicVapor; }
	//float* getDefaultWind() { return m_defaultVel; }

	//------------------------------------------


private:

	/// <summary>
	/// Launches kernel for all grids accordingly, passes correct grid and level for the first 2 argument.
	/// Meaning the kernel you pass has to have 'gridTable and int' as the first 2 arguments.
	/// </summary>
	/// <typeparam name="Kernel">Kernel with gridTable and int as first 2 arguments</typeparam>
	/// <typeparam name="...Args">Extra arguments of the kernel</typeparam>
	/// <param name="kernel">Kernel with gridTable and int as first 2 arguments</param>
	/// <param name="countSharedData">Amounts of shared data with the size of the block + halo</param>
	/// <param name="...">Extra arguments of the kernel</param>
	template<typename Kernel, typename... Args>
	void multiGridKernelLauncher(Kernel kernel, unsigned int countSharedData, Args...);

	template<typename Kernel, typename... Args>
	void multiGridKernelLauncherGround(Kernel kernel, unsigned int countSharedData, Args...);

	template<typename Kernel, typename... Args>
	void multiGridKernelLauncherY(Kernel kernel, unsigned int sharedBytes, Args...);

	template<typename Kernel, typename... Args>
	void multiGridKernelLauncherNoHalo(Kernel kernel, unsigned int sharedBytes, Args...);

	// Double buffer setup for the grid
	gridDataSkyGPU m_envGrid{};

	gridDataGroundGPU m_groundGrid{};
	simInfo simKernelInfo{};
	const simParams& m_params;

	bool allocatedData{ false };

	float m_time = 43200.0f; //0 to 86.400 time in seconds
	static constexpr float m_dayLightDuration = 14.0f;
	static constexpr float m_hourOfSunrise = 6.0f;
	float m_longitude = 52.37f; //Longitude on earth, 52.37 is Amsterdam
	int m_day = 130; //Day of the year
	float m_sunStrength = 1.0f;
	bool m_pauseDiurnal = false;

	launchDims m_launchDimGhost[MAXGRIDRESOLUTIONS]; // Launch diomensions with ghost cells included.
	launchDims m_launchDimGhostGround[MAXGRIDRESOLUTIONS]; // Launch diomensions ground with ghost cells included.

	// Graphs (2 buffers)
    std::map<float*, hipGraphExec*> m_diffuseExecutionGraphs{};
    std::map<std::pair<float*, int>, hipGraphExec*> m_advectExecutionGraphs{};
    hipGraphExec* m_pressureprojectExecutionGraph{nullptr};

	// Events
	void* m_simCopyReadyEvent;
	void* m_renderCopyReadyEvent;
	void* m_maxVelEvent;
	gridDataSkyGPU m_middleManBuffer;

	//GPU variables
	float* m_array;
	float* m_outputArray;
	float* m_storPres; // Storage for previous pressure outcome
	float* m_density;

	float* m_oldDensityAir;
	float* m_densityAir;// kg/m3 Used to pressure project

	Neigh* m_neighbourData;
	microPhysicsParams* m_microPhysRes;//Used for microphysics

	int* m_GHeight;
	int* m_dummyGHeight;

	float* m_defaultPressure;
	float* m_defaultVelX;
	float* m_defaultVelZ;
	float* m_isentropicTemp;
	float* m_isentropicVapor;
	float* m_dummyArrayY;
	float* m_dummyArrayY2;

	float* m_dummyArrayGround;
	float* m_dummyArrayGround2;

	float* m_condens;
	float* m_depos;
	float* m_freeze;
	
	float* m_precon; //Precon (pressure projection)
#ifdef GPU_COMPILER // Only GPU variable
	float4* m_A; //A matrix (pressure projection)
#else 
	float* dummy;
#endif

	//Single values
	float* m_singleStor0;
	float* m_dtStor;
	int* m_singleStor1;
	float* m_sigma0;
	float* m_sigma1;
	int* m_firstValid;
	bool* m_storBool;

	//Extra Storage
	float* m_stor0;
	float* m_stor1;
	float* m_stor2;

	// Max velocity/substep variables
	float* m_storGrid3;
	float* m_subDtGrids;
	int m_subStepsGrids[MAXGRIDRESOLUTIONS];
	int m_maxVelGrids[MAXGRIDRESOLUTIONS];
	bool m_maxVelInit{ false };

	// extra variables
	bool m_groundChanged{ true };
	bool m_updateGround{ true }; // Ground has changed, but has to updateInput variables still
	bool m_updatingSimulation{ false }; // Shared data to check if simulation is running or finished
    bool m_microPhysDataActive{false};
    glm::ivec3 m_microPhysMinPos{-1, -1, -1};
    glm::ivec3 m_microPhysMaxPos{-1, -1, -1};
	

	// Debug arrays, allocated data
    float* m_debugArray0 = nullptr, *m_debugArray1 = nullptr, *m_debugArray2 = nullptr;
};


