#include "utils.cuh"

#include "msvc_defines.h"
#include <hip/hip_runtime.h>

// Cu file needed for the hip implementation.

// Retrieve grid and block dimensions based on current hardware
__host__ void getGridBlockDims(simParams p, dim3& _gridDim, dim3& _blockDim)
{
    // Reset current ones
    _gridDim = dim3(1,1,1);
    _blockDim = dim3(1,1,1);
    // Set block and grid dimension based on GPU specs.
    hipDeviceProp_t prop;
    hipGetDeviceProperties(&prop, 0);
    unsigned int totalThreadsPerBlock = prop.maxThreadsPerBlock / 4;  // Use smaller threads so we have more leeway
    unsigned int totalBlocksPerGrid = prop.maxBlocksPerMultiProcessor * prop.multiProcessorCount;
    // unsigned int totalRegsPerThread = prop.regsPerBlock / totalThreadsPerBlock;
    //  Set block dimensions to be square root of the max threads available. Making use of as much threads as possible
    const unsigned int threadsBlock = uint32_t(floor(sqrt(totalThreadsPerBlock)));
    // If one side is smaller than 1 block, we still want to use as many threads as possible per block
    if (totalThreadsPerBlock > unsigned(p.data[0].sizeX))
    {
        _blockDim.x = p.data[0].sizeX;
        _blockDim.y = std::min(uint32_t(p.data[0].sizeY), uint32_t(double(totalThreadsPerBlock) / double(_blockDim.x)));
    }
    // else if (threadsBlock > GRIDSIZESKYY)
    //{
    //	_blockDim.y = GRIDSIZESKYY;
    //	_blockDim.x = std::min(uint32_t(GRIDSIZESKYX), uint32_t(double(totalThreadsPerBlock) / double(_blockDim.y)));
    // }
    else
    {
        // TODO: Just put all to x axis instead?
        _blockDim.x = std::min(uint32_t(p.data[0].sizeX), threadsBlock);
        _blockDim.y = std::min(uint32_t(p.data[0].sizeY), threadsBlock);
    }

    // Amount of blocks on the x and y axis is determined by how big our grid is
    _gridDim.x = unsigned(ceil(double(p.data[0].sizeX) / double(_blockDim.x)));
    _gridDim.y = unsigned(ceil(double(p.data[0].sizeY) / double(_blockDim.y)));
    // Error Check
    if (_gridDim.x * _gridDim.y >= totalBlocksPerGrid)
    {
        printf(
            "Error: current simulation size is greater than available theads and blocks on the x and y axis, use a smaller "
            "simulation size!\n");
        return;
    }
    // Depth is determined by how many blocks we have in total and use per z slice.
    _gridDim.z =
        unsigned(std::min(double(p.data[0].sizeZ), floor(double(totalBlocksPerGrid) / double(_gridDim.x * _gridDim.y))));
}

__host__ void getGridBlockDimsMultRes(simParams& p, dim3& _gridDim, dim3& _blockDim)
{
    // Reset current ones
    _gridDim = dim3(0, 0, 0);
    _blockDim = dim3(1, 1, 1);

    // Set default block size
    _blockDim = dim3(128, 2, 1);

    // Set block and grid dimension based on GPU specs.
    hipDeviceProp_t prop;
    hipGetDeviceProperties(&prop, 0);
    unsigned int totalThreadsPerBlock = prop.maxThreadsPerBlock / 2;  // Use smaller threads so we have more leeway
    unsigned int totalBlocksPerGrid = prop.maxBlocksPerMultiProcessor * prop.multiProcessorCount;

    // Divide total available by 2 to have some leeway
    if (_blockDim.x * _blockDim.y * _blockDim.z > prop.maxThreadsPerBlock / 2)
    {
        printf("CLOUDLIB WARNING: default blocksize is greater than available blocks\n");
        return;
    }

    // Sum up blocks needed for every grid resolution.
    int blocksNeeded = 0;
    int totalCells = 0;
    for (int i = 0; i < p.grids; i++)
    {
        // Z is not included in block size, reduce with resolution decrease to not count the relexation zone.
        const int ghostCells = i == 0 ? 0 : p.data[i].resDecrease * 2;
        const int blockSizeX = p.data[i].sizeX - ghostCells;
        int blocksX = int(std::ceil(float(blockSizeX) / float(_blockDim.x)));

        // If extra resources over on x axis, put them on the y axis
        float blocksOver = float(totalThreadsPerBlock) / float(blocksX * blockSizeX);
        _blockDim.y = std::max(int(_blockDim.y), int(std::floor(blocksOver)));

        int blocksY = int(std::ceil(float(p.data[i].sizeY) / float(_blockDim.y)));
        int blocksZ = (p.data[i].sizeZ - ghostCells) / 2;
        _gridDim.x += blocksX;
        _gridDim.y += blocksY;
        _gridDim.z += blocksZ;
        blocksNeeded += blocksX * blocksY * blocksZ;

        p.data[i].gridDimX = blocksX;
        p.data[i].gridDimY = blocksY;
        p.data[i].gridDimZ = blocksZ;
        p.data[i].blockDimX = blockSizeX;
        p.data[i].blockDimY = _blockDim.y;
        p.data[i].blockDimZ = _blockDim.z;

        totalCells += p.data[i].size;
        if (i != 0)
        {
            // Remove current grid size (divided by resolution decrease) from parent grid, remove 1 from Z and X to account for overlapping parent with ghost cells.
            int resdec = p.data[i].resDecrease;
            totalCells -= (p.data[i].sizeX - resdec) * p.data[i].sizeY * (p.data[i].sizeZ - resdec) / resdec;
        }

        // TODO: remove later when everything is hooked up:
        _blockDim.x = blockSizeX;

        p.data[i].invBlockSpreadDepth = 1.0f / (float(blocksZ) / float(p.data[i].sizeZ - ghostCells));
    }


    // If we have more than enough threads, lets not worry about dividing them evenly
    if (blocksNeeded >= totalBlocksPerGrid) 
    {
        //... Grids are already set in previous loop
    }
    else
    {
        // Now we need to divide them somehow ...
    }
}

__global__ void validityCheck(float* array, float minValid, float maxValid, int depth, int* valid)
{
    const int x = threadIdx.x;
    const int y = blockIdx.x;
    int z = 0;

    for (z = 0; z < depth; z++)
    {
        const int idx = x + y * blockDim.x + z * blockDim.x * gridDim.x;
        if (array[idx] < minValid || array[idx] > maxValid) *valid = 1;
    }
}
