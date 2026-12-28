#pragma once

#include "config.hpp"


#include <iostream>
#include <mutex>
#include <cstdint>
#include <type_traits>
#undef NDEBUG
#include <cassert>

#include "gpu_defines.h"
#ifdef GPU_COMPILER
#include "msvc_defines.h"
#include <hip/hip_runtime.h>
#endif

// Global mutex to lock parts of code for threading
// Recursive mutex for possible multiple locks
inline std::recursive_mutex mtx;

inline void lockGlobal() { mtx.lock(); }

inline void unlockGlobal() { mtx.unlock(); }   

struct dim3;

// Both branch for host and device due to difference in variable location
__host__ __device__ inline int getIdx(const gridData& p, int x, int y, int z)
{
	int idx = x + y * p.sizeX + z * p.sizeX * p.sizeY;
    if (idx < 0 || idx > p.sizeX * p.sizeY * p.sizeZ)
    {
        printf("BROKEN IDX %i, x %i, y %i, z %i, gridSizeY %i\n", idx, x, y, z, p.sizeY);
        assert(false);
        return 0;
    }
    return idx;
}

// Get the index of child at the current parent coordinates. (Gets cell on the lowest x,y,z value) 
__host__ __device__ inline int getIdxChild(const gridData& child, int x, int y, int z)
{
    return ((x - child.offsetX) * child.resDecrease) * 
            y * child.sizeX * 
            ((z - child.offsetZ) * child.resDecrease) * child.sizeX * child.sizeY;
}

// Get current index with child removed, assumes current level has a child!
// Use the lookup table when on device, this is only for host
__host__ void getIdxWithChild(const gridTable& p, int level, int x, int y, int z, int& output, int& outputGround);

__host__ __device__ inline void getCoord(const gridData& p, const int index, int& x, int& y, int& z)
{
    // If invalid, TODO: does return too early due to p.size not being x * y * z?
    if (index < 0 || index >= p.size)
    {
        x = 0;
        y = 0;
        z = 0;
        return;
    }
    const int xy = index % (p.sizeX * p.sizeY);
    x = xy % p.sizeX;
    y = (xy - x) / p.sizeX;
    z = (index - xy) / (p.sizeX * p.sizeY);
}

__host__ __device__ inline void getCoordGround(const gridData& p, const int index, int& x, int& z)
{
    // If invalid TODO: does return too early due to p.sizeGround not being x * z?
    if (index < 0 || index >= p.sizeGround)
    {
        x = 0;
        z = 0;
        return;
    }
    x = index % p.sizeX;
    z = (index - x) / p.sizeX;
}

// Get the coordinate of child at the current parent coordinates. (Gets cell on the lowest x,y,z value) 
// x, y, z are in and outputs
__host__ __device__ inline void getCoordChild(const gridData& child, int& x, int& y, int& z)
{
    x = (x - child.offsetX) * child.resDecrease;
    y = y * child.resDecrease;
    z = (z - child.offsetZ) * child.resDecrease;
}

// Get the coordinate of child at the current parent coordinates of the ground. (Gets cell on the lowest x or z value) 
// x and z are in and outputs
__host__ __device__ inline void getCoordChildGround(const gridData& child, int& x, int& z)
{
    x = (x - child.offsetX) * child.resDecrease;
    z = (z - child.offsetZ) * child.resDecrease;
}

// Get the coordinate of child at the current parent index. (Gets cell on the lowest x,y,z value) 
// x, y, z are outputs
__host__ __device__ inline void getCoordChild(const gridData& parent, const gridData& child, const int index, int& x, int& y, int& z)
{
    // Simply get coordinates from parent, and then offset to child
    getCoord(parent, index, x, y, z);
    getCoordChild(child, x, y, z);
}

// Get the coordinate of child at the current parent index of the ground. (Gets cell on the lowest x or z value) 
// x and z are outputs
__host__ __device__ inline void getCoordChildGround(const gridData& parent, const gridData& child, const int index, int& x, int& z)
{
    // Simply get coordinates from parent, and then offset to child
    getCoordGround(parent, index, x, z);
    getCoordChildGround(child, x, z);
}

// Check if coordinate is inside a child grid, simple AABB check (accounts for parent overlapping with ghost cell)
__host__ __device__ inline bool isInChild(const gridData& child, int x, int z)
{
    return (x >= child.offsetX + 1) && (z >= child.offsetZ + 1) &&
        (x < ((child.offsetX + 1) + (child.sizeX / child.resDecrease - 2))) &&
        (z < ((child.offsetZ + 1) + (child.sizeZ / child.resDecrease - 2)));
}

// Check if coordinate is inside a child grid, simple AABB check (does NOT accounts for parent overlapping with ghost cell)
__host__ __device__ inline bool isInChildOverlap(const gridData& child, int x, int z)
{
    return (x >= child.offsetX) && (z >= child.offsetZ) &&
        (x < (child.offsetX + (child.sizeX / child.resDecrease))) &&
        (z < (child.offsetZ + (child.sizeZ / child.resDecrease)));
}

// Check if index is inside child grid
__host__ __device__ inline bool isInChild(const gridData& parent, gridData& child, int idx)
{
    int x, y, z;
    getCoord(parent, idx, x, y, z);
    return isInChild(child, x, z);
}

__host__ __device__ inline bool isOutside(const gridData& p, int x, int y, int z)
{
	if (x + 1 > p.sizeX) return true;
    else if (x < 0) return true;
    if (y + 1 > p.sizeY) return true;
    else if (y < 0) return true;
    if (z + 1 > p.sizeZ) return true;
	else if (z < 0) return true;
	return false;
}

__host__ __device__ inline bool isOutside(const gridTable& p, int idx)
{
	if (idx >= p.totalSize || idx < 0) return true;
	return false;
}

__host__ __device__ inline bool hasChild(const gridTable& p, int level)
{
    return level < MAXGRIDRESOLUTIONS - 1 && p.grid[level + 1].resDecrease != -1;
}

__host__ __device__ inline int getAdjustedOffsetX(const gridTable& p, int level, const int z)
{
    const gridData& grid = p.grid[level];
    if (!hasChild(p, level)) return grid.sizeX;
    const gridData& child = p.grid[level + 1];
    int invResDec = 1 / child.resDecrease;
    bool atZ = !(z < child.offsetZ + 1 || z > child.offsetZ + (child.sizeZ * invResDec - 2));
    if (!atZ) return grid.sizeX;
    else return grid.sizeX - (child.sizeX * invResDec) + 2; // Dont forget to add 2 overlapping cells back
}

__host__ __device__ inline int getAdjustedOffsetZ(const gridTable& p, int level, const int x, const int y, const int z, int idx = -1, bool backwards = false)
{
    const gridData& grid = p.grid[level];
    if (!hasChild(p, level)) return backwards ? -grid.sizeX * grid.sizeY : grid.sizeX * grid.sizeY;
    if ((backwards && z == 0) || (!backwards && z == grid.sizeZ - 1)) return 0; // invalid idx

    int newIdx = backwards ? grid.indices[getIdx(grid, x, y, z - 1)] : grid.indices[getIdx(grid, x, y, z + 1)];
    if (idx != -1) return (newIdx + grid.idxOffset) - idx;
    else return newIdx - grid.indices[getIdx(grid, x, y, z)];
}

__host__ __device__ inline int getAdjustedOffsetGroundZ(const gridTable& p, int level, const int x, const int z, int idx = -1, bool backwards = false)
{
    const gridData& grid = p.grid[level];
    if (!hasChild(p, level)) return backwards ? -grid.sizeX : grid.sizeX;
    if ((backwards && z <= 0) || (!backwards && z >= grid.sizeZ - 1)) return 0; // invalid idx

    int newIdx = backwards ? grid.indicesGround[x + (z - 1) * grid.sizeX] : grid.indicesGround[x + (z + 1) * grid.sizeX];
    if (idx != -1) return (newIdx + grid.idxOffsetGround) - idx;
    else return newIdx - grid.indicesGround[x + z * grid.sizeX];
}

// Retrieve grid and block dimensions based on current hardware
__host__ void getGridBlockDims(simParams p, dim3& _gridDim, dim3& _blockDim);

__host__ void getGridBlockDimsMultRes(simParams& p, bool ghostCells = true);

// Initializes the indices lookup table
__global__ void setSimGridIndices(gridTable p, int level);


__global__ void validityCheck(float* array, float minValid, float maxValid, int depth, int* valid);


#ifdef GPU_COMPILER

// Convert unsigned long long to texture object with correct cast based on AMD or NVIDIA
__host__ __device__ inline hipTextureObject_t toTexObj(unsigned long long texture)
{
#if defined(__HIP_PLATFORM_AMD__)
        return reinterpret_cast<hipTextureObject_t>(static_cast<uintptr_t>(texture)); // AMD handles as pointer
#else
        return static_cast<hipTextureObject_t>(texture); // NVIDIA handles as normal object
#endif
}

// Convert texture object to unsigned long long correctly based on AMD or NVIDIA
__host__ __device__ inline unsigned long long fromTexObj(hipTextureObject_t texture)
{
#if defined(__HIP_PLATFORM_AMD__) 
        return static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(texture)); // AMD handles as pointer
#else
        return static_cast<unsigned long long>(texture); // NVIDIA handles as normal object
#endif
}

#endif