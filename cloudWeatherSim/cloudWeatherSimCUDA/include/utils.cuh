#pragma once

#include "config.hpp"

#include <iostream>
#include <mutex>
#include <cstdint>
#include <type_traits>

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
__host__ __device__ inline int getIdx(simParams::gridData p, int x, int y, int z)
{
	return x + y * p.sizeX + z * p.sizeX * p.sizeY;
}

// Get the index of child at the current parent coordinates. (Gets cell on the lowest x,y,z value) 
__host__ __device__ inline int getIdxChild(simParams::gridData child, int x, int y, int z)
{
    return ((x - child.offsetX) * child.resDecrease) * 
            y * child.sizeX * 
            ((z - child.offsetZ) * child.resDecrease) * child.sizeX * child.sizeY;
}

__host__ __device__ inline void getCoord(simParams::gridData p, const int index, int& x, int& y, int& z)
{
    // If invalid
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

// Get the coordinate of child at the current parent coordinates. (Gets cell on the lowest x,y,z value) 
// x, y, z are in and outputs
__host__ __device__ inline void getCoordChild(simParams::gridData child, int& x, int& y, int& z)
{
    x = (x - child.offsetX) * child.resDecrease;
    y = y * child.resDecrease;
    z = (z - child.offsetZ) * child.resDecrease;
}

// Get the coordinate of child at the current parent index. (Gets cell on the lowest x,y,z value) 
// x, y, z are outputs
__host__ __device__ inline void getCoordChild(simParams::gridData parent, simParams::gridData child, const int index, int& x, int& y, int& z)
{
    // Simply get coordinates from parent, and then offset to child
    getCoord(parent, index, x, y, z);
    getCoordChild(child, x, y, z);
}


__host__ __device__ inline bool isOutside(simParams::gridData p, int x, int y, int z)
{
	if (x + 1 > p.sizeX) return true;
    else if (x < 0) return true;
    if (y + 1 > p.sizeY) return true;
    else if (y < 0) return true;
    if (z + 1 > p.sizeZ) return true;
	else if (z < 0) return true;
	return false;
}

__host__ __device__ inline bool isOutside(simParams::gridData p, int idx)
{
	if (idx + 1 > p.size || idx < 0) return true;
	return false;
}

// Retrieve grid and block dimensions based on current hardware
__host__ void getGridBlockDims(simParams p, dim3& _gridDim, dim3& _blockDim);

__host__ void getGridBlockDimsMultRes(simParams& p, dim3& _gridDim, dim3& _blockDim);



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