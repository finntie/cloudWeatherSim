#pragma once
#include <stdint.h> // uint32_t
#include <stdio.h>

//Do we want to use the GPU? (CPU is very unstable if not working at all atm)
#define USE_GPU 1

// Data graph
#define MAXGRAPHLENGTH 100

#define BOUNDSTEMP boundsEnv{ CUSTOM, CUSTOM, CUSTOM}
#define BOUNDSVAPOR boundsEnv{ CUSTOM, CUSTOM, CUSTOM}
#define BOUNDSVELXZ boundsEnv{ CUSTOM, CUSTOM, DIRICHLET}
#define BOUNDSVELY boundsEnv{ NEUMANN, NEUMANN, DIRICHLET}
#define BOUNDSAPPLYA boundsEnv{ NEUMANN, DIRICHLET, DIRICHLET }
#define BOUNDSDENSITY boundsEnv{ NEUMANN, NEUMANN, DIRICHLET }
#define BOUNDSBUOYANCY boundsEnv{ CUSTOM, CUSTOM, DIRICHLET }
#define BOUNDSPRESPROJ boundsEnv{ NEUMANN, NEUMANN, NEUMANN } // NEUMANN in presProj means solid boundaries, DIRICHLET means free boundaries 
#define BOUNDSMIXINGRATIOS boundsEnv{ DIRICHLET, DIRICHLET, DIRICHLET}

// Wrapper for CPU/GPU functions
#include "gpu_defines.h"
#ifdef GPU_COMPILER
#include "msvc_defines.h"
#include <hip/hip_runtime.h>
#endif

#define MAXGRIDRESOLUTIONS 4

struct gridData
{
	int   resDecrease; // Resolution decrease starting from the grand parent
	float voxelSize; // Voxel size of current grid
	int   idxOffset, idxOffsetGround, idxOffsetY; // Offset of different indices
	int   sizeX, sizeY, sizeZ; // X and Z resolution starting from parent to children (Size Y gets adjusted automatically to be the same height as the grand parent)
	int   size, sizeGround; // Sizes of each grid
	int   offsetX, offsetZ; // Offset on the X and Z axis for each grid. The grand parent does not have an offset.
	float invBlockSpreadDepth;
	int* indices; // Maps normal index to index with child taken into account, need to add idxOffset
	int* indicesGround; // Maps normal ground index to ground index with child taken into account, need to add idxOffsetGround
	int* indicesCPU; // Same as above but for the CPU side
	int* indicesGroundCPU; // Also maps indices correctly on CPU
};

struct gridTable
{
	int grids; // Total amount of grid resolutions
	int totalSize, totalGroundSize, totalYSize; // Totalsize includes overlapping parent cells with ghost cells
	gridData grid[MAXGRIDRESOLUTIONS];
};

struct launchDims
{
	// Get filled when calculating for block and grid dimensions
	int gridDimX, gridDimY, gridDimZ;
	int blockDimX, blockDimY, blockDimZ;
};

// Holds data of the simulation sizes
// If multiple resolutions, the 'grand parent' is the main grid parent with children following
struct simParams
{
	gridTable table;
	launchDims dataLaunch[MAXGRIDRESOLUTIONS];
	launchDims dataLaunchGround[MAXGRIDRESOLUTIONS];

	// Creates instance and initializes the grand parent
	__host__ __device__ static simParams create(float _voxelsize, int x, int y, int z)
	{
		return { gridTable{1, {x * y * z}, {x * z}, {y}, gridData{{1}, {_voxelsize}, {0}, {0}, {0}, {x}, {y}, {z}, {x * y * z}, {x * z}, {0}, {0}, {1.0f}}}, launchDims{0,0,0,0,0,0} };
	}
};


//Storage array for setting boundary conditions easier.
enum envType : unsigned char
{
	GHOST = 0 << 0, // In-between cells of nested grids
	SKY = 1 << 0,
	GROUND = 1 << 1,
	CHILD = 1 << 2, // Child cell of nested grid
	// NOTE: if adding 1 more type, 'Neigh' needs to increase in size
};

struct singleNeigh
{
	singleNeigh() = default;
	singleNeigh(bool outside, envType type) : outside(outside), type(type) {}
	inline bool valid() { return (!outside && ((type & SKY) == SKY)); }
	bool outside{ false };
	envType type{ SKY };
};

//Struct containing neighbouring values
struct Neigh
{
	//With forward being +z and backward -z
	//singleNeigh left, right, up, down, forward, backward, current;
	static constexpr uint32_t envTypeSize = 3;
	static constexpr uint32_t outsideSize = 1;
	static constexpr uint32_t fullSizeMask = envTypeSize + outsideSize;
	static constexpr uint32_t resetMask = (1u << fullSizeMask) - 1; // Fill 'size' bits with 1's 
	static constexpr uint32_t typeMask = (1u << envTypeSize) - 1;

	// 0000-0000 0000-0000 0000-0000 0000-0000

	// To set values:
	// 1. Reset part of the data we want to set, using a mask (for example: ~7u << 3 means grab inverse of 3 bits, move this 3 bits to the left, which creates a mask for our backward)
	// 2. Set the bool, simply using a or bitwise operation, shifting the bool first to the correct point.
	// 3. Only use first 2 bits of the envType, shift to correct place in data, then use or bitwise operation to set the data.
	__host__ __device__ void setCurrent(bool outside, envType type)  { data &= ~(resetMask << (fullSizeMask * 0)); data |= (uint32_t(outside) << (fullSizeMask * 0)); data |= (uint32_t(type) << (outsideSize + fullSizeMask * 0)); }
	__host__ __device__ void setBackward(bool outside, envType type) { data &= ~(resetMask << (fullSizeMask * 1)); data |= (uint32_t(outside) << (fullSizeMask * 1)); data |= (uint32_t(type) << (outsideSize + fullSizeMask * 1)); }
	__host__ __device__ void setForward(bool outside, envType type)  { data &= ~(resetMask << (fullSizeMask * 2)); data |= (uint32_t(outside) << (fullSizeMask * 2)); data |= (uint32_t(type) << (outsideSize + fullSizeMask * 2)); }
	__host__ __device__ void setDown(bool outside, envType type)     { data &= ~(resetMask << (fullSizeMask * 3)); data |= (uint32_t(outside) << (fullSizeMask * 3)); data |= (uint32_t(type) << (outsideSize + fullSizeMask * 3)); }
	__host__ __device__ void setUp(bool outside, envType type)       { data &= ~(resetMask << (fullSizeMask * 4)); data |= (uint32_t(outside) << (fullSizeMask * 4)); data |= (uint32_t(type) << (outsideSize + fullSizeMask * 4)); }
	__host__ __device__ void setRight(bool outside, envType type)    { data &= ~(resetMask << (fullSizeMask * 5)); data |= (uint32_t(outside) << (fullSizeMask * 5)); data |= (uint32_t(type) << (outsideSize + fullSizeMask * 5)); }
	__host__ __device__ void setLeft(bool outside, envType type)     { data &= ~(resetMask << (fullSizeMask * 6)); data |= (uint32_t(outside) << (fullSizeMask * 6)); data |= (uint32_t(type) << (outsideSize + fullSizeMask * 6)); }

	// Constructs the envType based on bool input
	__host__ __device__ static void getEnvType(envType& type, bool ground, bool ghost, bool child) { type = ghost ? GHOST : envType(!ground * SKY | ground * GROUND | child * CHILD); }

	__host__ __device__ constexpr static bool has(envType type, envType flag) { return flag == GHOST ? type == GHOST : (type & flag) == flag; }


	// Get if value is outside the grid
	__host__ __device__ bool getOutsideCurrent()  const { return bool(data & (outsideSize << (fullSizeMask * 0))); }
	__host__ __device__ bool getOutsideBackward() const { return bool(data & (outsideSize << (fullSizeMask * 1))); }
	__host__ __device__ bool getOutsideForward()  const { return bool(data & (outsideSize << (fullSizeMask * 2))); }
	__host__ __device__ bool getOutsideDown()     const { return bool(data & (outsideSize << (fullSizeMask * 3))); }
	__host__ __device__ bool getOutsideUp()       const { return bool(data & (outsideSize << (fullSizeMask * 4))); }
	__host__ __device__ bool getOutsideRight()    const { return bool(data & (outsideSize << (fullSizeMask * 5))); }
	__host__ __device__ bool getOutsideLeft()     const { return bool(data & (outsideSize << (fullSizeMask * 6))); }

	// Get the environment type of the value
	__host__ __device__ envType getTypeCurrent()  const { return envType(char(data >> (outsideSize + fullSizeMask * 0) & typeMask)); }
	__host__ __device__ envType getTypeBackward() const { return envType(char(data >> (outsideSize + fullSizeMask * 1) & typeMask)); }
	__host__ __device__ envType getTypeForward()  const { return envType(char(data >> (outsideSize + fullSizeMask * 2) & typeMask)); }
	__host__ __device__ envType getTypeDown()     const { return envType(char(data >> (outsideSize + fullSizeMask * 3) & typeMask)); }
	__host__ __device__ envType getTypeUp()       const { return envType(char(data >> (outsideSize + fullSizeMask * 4) & typeMask)); }
	__host__ __device__ envType getTypeRight()    const { return envType(char(data >> (outsideSize + fullSizeMask * 5) & typeMask)); }
	__host__ __device__ envType getTypeLeft()     const { return envType(char(data >> (outsideSize + fullSizeMask * 6) & typeMask)); }

	__host__ __device__ uint32_t getData() { return data; }

private:
	uint32_t data;


};

enum direction
{
	LEFT, RIGHT, UP, DOWN, FORWARD, BACKWARD, NONE
};

//Boundary condition
enum boundCon
{
	NEUMANN, DIRICHLET, CUSTOM
};

///- Sides 
///- Up
///- Ground
///Holds bounds for different direction, downwards is ALWAYS ground
struct boundsEnv
{
	//Sides meaning left, right, forward and backwards
	boundCon sides;
	boundCon up;
	//Ground includes downwards and possibly left and righ when there is ground
	boundCon ground;
};

// Parameter type
enum parameter
{
	POTTEMP, QV, QW, QC, QR, QS, QI, WINDX, WINDY, WINDZ, PGROUND, PRESSURE, DEBUG1, DEBUG2, DEBUG3
};

enum parameterGround
{
	TEMP, QRS, QGR, QGS, QGI
};

struct simInfo
{
	Neigh* neighbourData{ nullptr }; // Neighbouring data
};