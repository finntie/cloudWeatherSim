#include "math/cudaMath.cuh"

#include "msvc_defines.h"
#include <hip/hip_runtime.h>


__device__ unsigned long randomState = 1;

__global__ void setToValueManual(const gridData p, float* array, const float value, const int depth, const int offset, bool ghost)
{
    int gOffset = 0;
    if (ghost && p.resDecrease != 1) gOffset = p.resDecrease;
    const int x = threadIdx.x + gOffset;
    const int y = blockIdx.x;
    int z = gOffset;

    if (x >= p.sizeX - gOffset || y >= p.sizeY || z >= p.sizeZ - gOffset) return;

    for (; z < depth - gOffset; z++)
    {
        const int idx = x + y * blockDim.x + z * blockDim.x * gridDim.x + offset;
        array[idx] = value;
    }
}

__global__ void setToValue(const gridTable p, int level, float* array, const float value, bool ground, bool Y)
{
    const gridData& grid = p.grid[level];
    int gSize = grid.resDecrease == 1 || Y ? 0 : grid.resDecrease; // Ghost cell size

    int x = threadIdx.x + blockDim.x * blockIdx.x + gSize;
    int y = threadIdx.y + blockDim.y * blockIdx.y;
    int z = ground || Y ? threadIdx.z + blockDim.z * blockIdx.z + gSize : int(ceilf(float(blockIdx.z) * grid.invBlockSpreadDepth)) + gSize;  // Get z index from spread and block index on z dimension.

    if (x >= grid.sizeX - gSize || y >= grid.sizeY || z >= grid.sizeZ - gSize) return;

    int zEnd = ground || Y ? z + 1 : fminf(grid.sizeZ - gSize, ceilf(float(blockIdx.z + 1) * grid.invBlockSpreadDepth)) + gSize;
    for (; z < zEnd; z++)
    {
        int idx = Y ? y + grid.idxOffsetY : (ground ? grid.indicesGround[x + z * grid.sizeX] + grid.idxOffsetGround : grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset);
        if (idx >= (Y ? grid.idxOffsetY : (ground ? grid.idxOffsetGround : grid.idxOffset))) array[idx] = value;
    }
}

__global__ void multiplyValues(int3 size, float* array1, const float* array2, const int depth)
{
    const int x = threadIdx.x;
    const int y = blockIdx.x;
    int z = 0;

    if (x >= size.x || y >= size.y || z >= size.z) return;

    for (z = 0; z < depth; z++)
    {
        const int idx = x + y * blockDim.x + z * blockDim.x * gridDim.x;
        array1[idx] *= array2[idx];
    }
}

__global__ void divideValuesManual(int3 size, float* array1, const float* array2, const int depth)
{
    const int x = threadIdx.x;
    const int y = blockIdx.x;
    int z = 0;

    if (x >= size.x || y >= size.y || z >= size.z) return;

    for (z = 0; z < depth; z++)
    {
        const int idx = x + y * blockDim.x + z * blockDim.x * gridDim.x;
        array1[idx] /= array2[idx];
    }
}

__global__ void divideValues(const gridTable p, int level, float* array1, const float* array2)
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

        float value = array2[idx];
        if (fabsf(value) - 1e-6f > 0.0f) // Quick 0 check
        {
            array1[idx] /= value;
        }
    }
}

__global__ void subtractValueManual(int3 size, float* array, const float value, const int depth)
{
    const int x = threadIdx.x;
    const int y = blockIdx.x;
    int z = 0;

    if (x >= size.x || y >= size.y || z >= size.z) return;

    for (z = 0; z < depth; z++)
    {
        const int idx = x + y * blockDim.x + z * blockDim.x * gridDim.x;
        // if (z == 16 && x == 16)printf("x %i, y %i, z %i, value = %f\n", x, y, z, array[idx]);
        array[idx] -= value;
        // if (z == 16 && x == 16)printf("x %i, y %i, z %i, value2 = %f\n", x, y, z, array[idx]);
    }
}

__global__ void subtractArray(const gridTable p, int level, float* array1, const float* array2)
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
        if (idx >= grid.idxOffset) array1[idx] -= array2[idx];        
    }
}

__global__ void debugPrintArrayManual(int3 size, const float* array, const int depth)
{
    const int x = threadIdx.x;
    const int y = blockIdx.x;
    int z = 0;

    if (x >= size.x || y >= size.y || z >= size.z) return;

    for (z = 0; z < depth; z++)
    {
        const int idx = x + y * blockDim.x + z * blockDim.x * gridDim.x;
        printf("DebugPrintArray (X: %i, Y: %i, Z: %i) = array[%i]: %e\n", x, y, z, idx, array[idx]);
    }
}

// float
__global__ void debugPrintArray(gridTable p, int level, const float* array, bool ground, bool Y)
{
    gridData& grid = p.grid[level];
    int gSize = grid.resDecrease == 1 || Y ? 0 : grid.resDecrease; // Ghost cell size

    int x = threadIdx.x + blockDim.x * blockIdx.x + gSize;
    int y = threadIdx.y + blockDim.y * blockIdx.y;
    int z = ground || Y ? threadIdx.z + blockDim.z * blockIdx.z + gSize : int(ceilf(float(blockIdx.z) * grid.invBlockSpreadDepth)) + gSize;  // Get z index from spread and block index on z dimension.

    if (x >= grid.sizeX - gSize || y >= grid.sizeY || z >= grid.sizeZ - gSize) return;

    int zEnd = ground || Y ? z + 1 : fminf(grid.sizeZ - gSize, ceilf(float(blockIdx.z + 1) * grid.invBlockSpreadDepth)) + gSize;
    for (; z < zEnd; z++)
    {
        int idx = Y ? y + grid.idxOffsetY : (ground ? grid.indicesGround[x + z * grid.sizeX] + grid.idxOffsetGround : grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset);
        if (idx >= (Y ? grid.idxOffsetY : (ground ? grid.idxOffsetGround : grid.idxOffset))) printf("DebugPrintArray Grid: %i (X: %i, Y: %i, Z: %i) = array[%i]: %e\n", level, x, y, z, idx, array[idx]);
    }
}

// int
__global__ void debugPrintArrayI(gridTable p, int level, const int* array, bool ground)
{
    gridData& grid = p.grid[level];
    int gSize = grid.resDecrease == 1 ? 0 : grid.resDecrease; // Ghost cell size

    int x = threadIdx.x + blockDim.x * blockIdx.x + gSize;
    int y = threadIdx.y + blockDim.y * blockIdx.y;
    int z = ground ? threadIdx.z + blockDim.z * blockIdx.z + gSize : int(ceilf(float(blockIdx.z) * grid.invBlockSpreadDepth)) + gSize;  // Get z index from spread and block index on z dimension.

    if (x >= grid.sizeX - gSize || y >= grid.sizeY || z >= grid.sizeZ - gSize) return;

    int zEnd = ground ? z + 1 : fminf(grid.sizeZ - gSize, ceilf(float(blockIdx.z + 1) * grid.invBlockSpreadDepth)) + gSize;
    for (; z < zEnd; z++)
    {
        int idx = ground ? grid.indicesGround[x + z * grid.sizeX] + grid.idxOffsetGround : grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset;
        if (idx >= (ground ? grid.idxOffsetGround : grid.idxOffset)) printf("DebugPrintArray Grid: %i (X: %i, Y: %i, Z: %i) = array[%i]: %i\n", level, x, y, z, idx, array[idx]);
    }
}

__global__ void debugPrintArrayManual(int3 size, const int* array, const int depth)
{
    const int x = threadIdx.x;
    const int y = blockIdx.x;
    int z = 0;

    if (x >= size.x || y >= size.y || z >= size.z) return;

    for (z = 0; z < depth; z++)
    {
        const int idx = x + y * blockDim.x + z * blockDim.x * gridDim.x;
        printf("DebugPrintArray (X: %i, Y: %i, Z: %i) = array[%i]: %i\n", x, y, z, idx, array[idx]);
    }
}

__global__ void randomArrayManual(const gridData p, float* array, const float min, const float max, const int depth, const unsigned int seed, const int offset)
{
    int gOffset = 0;
    if (p.resDecrease != 1) gOffset = p.resDecrease;
    const int x = threadIdx.x + gOffset;
    const int y = blockIdx.x;
    int z = gOffset;

    if (x >= p.sizeX - gOffset || y >= p.sizeY || z >= p.sizeZ - gOffset) return;

    if (x == 0 && y == 0 && seed != 0) randomState = seed;

    const int precision = 1000;

    for (; z < depth - gOffset; z++)
    {
        const int idx = p.indices[x + y * blockDim.x + z * blockDim.x * gridDim.x] + offset;
        const float rand = float(randomCuda(randomState + idx) % precision) / float(precision);
        array[idx] += rand * (max - min) + min;
    }
}

__global__ void randomArray(const gridTable p, const int level, float* array, const float min, const float max, const unsigned int seed, const bool ground)
{
    const gridData& grid = p.grid[level];
    int gSize = grid.resDecrease == 1 ? 0 : grid.resDecrease; // Ghost cell size
    int x = threadIdx.x + blockDim.x * blockIdx.x + gSize;
    int y = threadIdx.y + blockDim.y * blockIdx.y;
    int z = ground ? threadIdx.z + blockDim.z * blockIdx.z + gSize : int(ceilf(float(blockIdx.z) * grid.invBlockSpreadDepth)) + gSize;  // Get z index from spread and block index on z dimension.

    if (x >= grid.sizeX - gSize || y >= grid.sizeY || z >= grid.sizeZ - gSize) return;

    if (x == gSize && y == 0 && seed != 0) randomState = seed;

    const int precision = 1000;

    int zEnd = ground ? z + 1 : fminf(grid.sizeZ - gSize, ceilf(float(blockIdx.z + 1) * grid.invBlockSpreadDepth)) + gSize;
    for (; z < zEnd; z++) 
    {
        int idx = ground ? grid.indicesGround[x + z * grid.sizeX] + grid.idxOffsetGround : grid.indices[getIdx(grid, x, y, z)] + grid.idxOffset;
        if (idx < (ground ? grid.idxOffsetGround : grid.idxOffset)) continue;
        const float rand = float(randomCuda(randomState + idx) % precision) / float(precision);
        array[idx] += rand * (max - min) + min;
    }
}
