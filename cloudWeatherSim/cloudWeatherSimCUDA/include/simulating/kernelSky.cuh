#pragma once

#include "config.hpp"


void initKernelSky(void* stream);
void setConstantsKernelSky(float _simSpeed, float _simDt, void* stream);

//-----------------Diffusing----------------

__global__ void diffuseRedBlack(gridTable p, int level, const float* groundT, const float* pressures, const float* groundP, const float* defaultVal,
	const float* input, float* output, const float* dt, const int type, boundsEnv bounds, bool red, Neigh* neighbourInfo);
//------------------------------------------


//-----------------Advecting----------------

__global__ void advectGroundWaterGPU(const gridTable p, int level, const int* GHeight, float* Qrs, float* Qgr);

__global__ void advectPPMX(const gridTable p, int level, 
	const float* __restrict__ arrayIn,
	float* __restrict__ arrayOut,
	const float* __restrict__ defaultVal,
	const float* __restrict__ velfieldX,
	const float* __restrict__ defVelX,
	const Neigh* __restrict__  neighbour,
	const int* __restrict__ GHeight,
	const boundsEnv bounds,
	const float* dt,
	const direction windDir);
__global__ void advectPPMY(const gridTable p, int level, 
	const float* __restrict__ arrayIn,
	float* __restrict__ arrayOut,
	const float* __restrict__ defaultVal,
	const float* __restrict__ velfieldY,
	const Neigh* __restrict__  neighbour,
	const int* __restrict__ GHeight,
	const boundsEnv bounds,
	const float* dt,
	const direction windDir);
__global__ void advectPPMZ(const gridTable p, int level, 
	const float* __restrict__ arrayIn,
	float* __restrict__ arrayOut,
	const float* __restrict__ defaultVal,
	const float* __restrict__ velfieldZ,
	const float* __restrict__ defVelZ,
	const Neigh* __restrict__  neighbour,
	const int* __restrict__ GHeight,
	const boundsEnv bounds,
	const float* dt,
	const direction windDir);

__global__ void advectPrecipGPU(gridTable p, int level, const int* GHeight, float* Qj, const Neigh* neigh, const float* potTemp, const float* Qv,
	const float* pressures, const float* groundP, const int type, const float* dt);
//------------------------------------------


//-------------------Pressure Projection------------------

__global__ void dotProductGPU(gridTable p, int level, const int* GHeight, float* result, const float* a, const float* b);
__global__ void applyAGPU(gridTable p, int level, float* ouput, const float* input, const Neigh* neigh, const float4* A);
__global__ void applyPreconditionerGPU(gridTable p, int level, const int* GHeight, float* output, const float* precon, const float* div, float4* A);
__global__ void calculateDivergenceGPU(gridTable p, int level, const int* GHeight, float* divergence, const Neigh* neigh, const float* velX, const float* defVelX, const float* velY, const float* velZ, const float* defVelZ, const float* dens, const float* oldDens, const float* defaultDens);
__global__ void applyPresProjGPU(gridTable p, int level, const int* GHeight, const float* pressure, const Neigh* neigh, float* velX, float* velY, float* velZ, const float* density, const float* pressureEnv, const float dt, float* m_stor0);
__global__ void getMaxValue(const gridTable p, int level, const int* GHeight, float* output, const float* input);
__global__ void updatePandDiv(const gridTable p, int level, const int* GHeight, float* S1, float* S2, float* pressure, float* divergence, const float* s, const float* z);
__global__ void endIteration(const gridTable p, int level, const int* GHeight, float* S1, float* S2, float* s, const float* z);
__global__ void updatePressure(gridTable p, int level, const int* GHeight, float* envPressure, const float* presProj);
//------------------------------------------


//-------------------Ground------------------

__global__ void initGroundHeightGPU(const gridData grid, int* _GHeight, const float* noise, const float maxHeight);
__global__ void resetValueInGround(const gridTable p, int level, float* array, const int* _GHeight); // Requires ground launch parameters
__global__ void computeIsenTempGroundGPU(const gridTable p, int level, float* array, const float* isenTemp, const float* groundPressure, const float* pressures, const int* _GHeight);
__global__ void setTempsAtGroundGPU(gridTable p, int level, const int* GHeight, float* potTemps, const float* groundTemps, const float* pressures, const float* groundPressures);
//------------------------------------------


//-------------------Other------------------

__global__ void calculateCloudCoverGPU(gridTable p, int level, float* output, const float* Qc, const float* Qw, const int* GHeight);
__global__ void calculateGroundTempGPU(gridTable p, int level, float* groundT, const float irridiance, const float* LC);
__global__ void buoyancyGPU(const gridTable p, int level, const int* GHeight, float* velY, const Neigh* neigh, const float* potTemp, const float* Qv, const float* Qr, const float* Qs, const float* Qi,
	const float* defTemp, const float* defQv, const float* pressures, const float* groundP, float* buoyancyStor);
__global__ void addHeatGPU(gridTable p, int level, const float* _Qv, float* potTemp, float* condens, float* depos, float* freeze);
__global__ void computeNeighbourGPU(gridTable p, int level, const int* GHeight, Neigh* neigh);
__global__ void initAMatrix(const gridTable p, int level, const int* GHeight, float4* A, const Neigh* neigh, const float* density, const float* defDens);
__global__ void initPrecon(const gridTable p, int level, const int* GHeight, float* precon, const float4* A);

__global__ void updateRelaxZone(const gridTable p, int level, float* array, const float* defValue, const Neigh* neigh, const boundsEnv bounds, direction windDir);
__global__ void updateRelaxZoneGround(const gridTable p, int level, float* array, const float defValue, const boundCon boundaryConditionOutside);

__global__ void initDensity(const gridTable p, int level, const int* GHeight, float* densityAir, const float* potTemp, const float* pressures, const float* Qv, const float* groundP);
__global__ void calculateNewPressure(const gridTable p, int level, const int* GHeight, float* pressureEnv, const float* densityAir, const float* potTemp, const float* Qv, const float* GPressure);

//------------------------------------------


//-------------------Editor------------------

__global__ void applyBrushGPU(gridTable p, int level, const int* GHeight, float* array, float* array2, float* array3, int* groundGridStor, bool* changedGround, parameter paramType, const float brushSize, const int3 mousePos,
	const float brushSmoothnes, const float brushIntensity, const float applyValue, const float3 valueDir, const bool groundErase, const float dt);
__global__ void applySelectionGPU(gridTable p, int level, const int* GHeight, float* array, float* array2, float* array3, int* groundGridStor, bool* changedGround, parameter paramType, const int3 minPos, const int3 maxPos,
	const float applyValue, const float3 valueDir, const bool groundErase);
__global__ void compareAndResetValuesOutGround(gridTable p, int level, const int* oldGroundHeight, const int* newGroundHeight, const float* isentropicTemp, const float* isentropicVap,
	float* Qv, float* Qw, float* Qc, float* Qr, float* Qs, float* Qi, float* potTemp, float* velX, float* velY, float* velZ, float* pressure, float* defaultPressure);

//------------------------------------------


//------------------Helper------------------

__global__ void resetVelPressProj(const gridTable p, int level, const int* GHeight, const Neigh* neigh, float* velX, const float* defVelX, float* velY, float* velZ, const float* defVelZ);


__global__ void setToDefault(gridTable p, int level, const int* GHeight, float* array, const float* defaultValue);


//------------------------------------------
