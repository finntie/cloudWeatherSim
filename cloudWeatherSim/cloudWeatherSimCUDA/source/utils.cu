#include "utils.cuh"

#include "math/cudaMath.cuh"


// Cu file needed for the hip implementation.

__host__ void getIdxWithChild(const gridTable& p, int level, int x, int y, int z, int& output, int& outputGround)
{
    const gridData& parent = p.grid[level];
    if (!hasChild(p, level))
    {
        output = getIdx(parent, x, y, z);
        outputGround = x + z * parent.sizeX;
        return;
    }
    const gridData& child = p.grid[level + 1];
    if (isInChild(child, x, z))
    {
        output = -1;
        outputGround = - 1;
        return;
    }
    const float invResD = 1 / float(child.resDecrease);

    const int zOffset = child.offsetZ + 1;
    const int zSize = (child.sizeZ * invResD) - 2;
    const int xSize = (child.sizeX * invResD) - 2;
    bool atZ = z >= zOffset && z < zOffset + zSize; // At a valid z slice where removal could happen

    // With z removal we look how many rows on the z axis we already skipped, accounting for ghost cells also being valid indices
    const int zRemoval = clampf(z - zOffset, 0, zSize) * xSize * parent.sizeY; // Can use parentY because: childY / resDecrease = parentY
    const int zRemovalGround = clampf(z - zOffset, 0, zSize) * xSize;
    const int yRemoval = atZ ? y * xSize : 0;
    // With x removal we count the extra indices that still remain on the curremt row
    const int xRemoval = atZ ? clampf(x - (child.offsetX + 1), 0, xSize) : 0;

    output = getIdx(parent, x, y, z) - zRemoval - yRemoval - xRemoval;
    if (y == 0) outputGround = (x + z * parent.sizeX) - zRemovalGround - xRemoval;
}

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
    if (totalThreadsPerBlock > unsigned(p.table.grid[0].sizeX))
    {
        _blockDim.x = p.table.grid[0].sizeX;
        _blockDim.y = std::min(uint32_t(p.table.grid[0].sizeY), uint32_t(double(totalThreadsPerBlock) / double(_blockDim.x)));
    }
    // else if (threadsBlock > GRIDSIZESKYY)
    //{
    //	_blockDim.y = GRIDSIZESKYY;
    //	_blockDim.x = std::min(uint32_t(GRIDSIZESKYX), uint32_t(double(totalThreadsPerBlock) / double(_blockDim.y)));
    // }
    else
    {
        // TODO: Just put all to x axis instead?
        _blockDim.x = std::min(uint32_t(p.table.grid[0].sizeX), threadsBlock);
        _blockDim.y = std::min(uint32_t(p.table.grid[0].sizeY), threadsBlock);
    }

    // Amount of blocks on the x and y axis is determined by how big our grid is
    _gridDim.x = unsigned(ceil(double(p.table.grid[0].sizeX) / double(_blockDim.x)));
    _gridDim.y = unsigned(ceil(double(p.table.grid[0].sizeY) / double(_blockDim.y)));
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
        unsigned(std::min(double(p.table.grid[0].sizeZ), floor(double(totalBlocksPerGrid) / double(_gridDim.x * _gridDim.y))));
}

__host__ void getGridBlockDimsMultRes(simParams& p, bool useGhostCells)
{
    dim3 blockDim;
    dim3 gridDim;

    // Set default block size
    dim3 defBlockDim = dim3(128, 2, 1);
    dim3 defBlockDimGround = dim3(128, 1, 2);

    // Set block and grid dimension based on GPU specs.
    hipDeviceProp_t prop;
    hipGetDeviceProperties(&prop, 0);
    unsigned int totalThreadsPerBlock = prop.maxThreadsPerBlock / 2;  // Use smaller threads so we have more leeway
    unsigned int totalBlocksPerGrid = prop.maxBlocksPerMultiProcessor * prop.multiProcessorCount;

    // Divide total available by 2 to have some leeway
    if (defBlockDim.x * defBlockDim.y * defBlockDim.z > prop.maxThreadsPerBlock / 2)
    {
        printf("CLOUDLIB WARNING: default blocksize is greater than available blocks\n");
        return;
    }

    // Sum up blocks needed for every grid resolution.
    int totalCells = 0;
    for (int i = 0; i < p.table.grids; i++)
    {
        // Reset current ones
        gridDim = dim3(0, 0, 0);
        blockDim = dim3(1, 1, 1);

        // Z is not included in block size, reduce with resolution decrease to not count the relexation zone.
        const int ghostCells = i == 0 || !useGhostCells ? 0 : p.table.grid[i].resDecrease * 2;
        blockDim.x = std::min(p.table.grid[i].sizeX - ghostCells, int(totalThreadsPerBlock));
        gridDim.x = int(std::ceil(float(blockDim.x) / float(defBlockDim.x)));

        // If extra resources over on x axis, put them on the y axis
        float blocksOver = float(totalThreadsPerBlock) / float(gridDim.x * blockDim.x);
        blockDim.y = clampf(int(std::floor(blocksOver)), 1, p.table.grid[i].sizeY);
        gridDim.y = int(std::ceil(float(p.table.grid[i].sizeY) / float(blockDim.y)));
        
        // Make full use of all blocks if possible, else divide by 2 (or maybe 4)
        int blocksPerSlice = gridDim.x * gridDim.y;
        if (totalBlocksPerGrid >= blocksPerSlice * p.table.grid[i].sizeZ)
        {
            gridDim.z = (p.table.grid[i].sizeZ - ghostCells);
        }
        else gridDim.z = (p.table.grid[i].sizeZ - ghostCells) / 2;

        int blocksNeeded = gridDim.x * gridDim.y * gridDim.z;

        p.dataLaunch[i].gridDimX = gridDim.x;
        p.dataLaunch[i].gridDimY = gridDim.y;
        p.dataLaunch[i].gridDimZ = gridDim.z;
        p.dataLaunch[i].blockDimX = blockDim.x;
        p.dataLaunch[i].blockDimY = blockDim.y;
        p.dataLaunch[i].blockDimZ = blockDim.z;

        totalCells += p.table.grid[i].size;
        if (i != 0)
        {
            // Remove current grid size (divided by resolution decrease) from parent grid, remove 1 from Z and X to account for overlapping parent with ghost cells.
            int resdec = p.table.grid[i].resDecrease;
            totalCells -= (p.table.grid[i].sizeX - resdec) * p.table.grid[i].sizeY * (p.table.grid[i].sizeZ - resdec) / resdec;
        }

        p.table.grid[i].invBlockSpreadDepth = 1.0f / (float(gridDim.z) / float(p.table.grid[i].sizeZ - ghostCells));
    }

    // Also for the ground
    for (int i = 0; i < p.table.grids; i++)
    {
        // Reset current ones
        gridDim = dim3(0, 0, 0);
        blockDim = dim3(1, 1, 1);

        // Z is not included in block size, reduce with resolution decrease to not count the relexation zone.
        const int ghostCells = i == 0 || !useGhostCells ? 0 : p.table.grid[i].resDecrease * 2;
        blockDim.x = std::min(p.table.grid[i].sizeX - ghostCells, int(totalThreadsPerBlock));
        gridDim.x = int(std::ceil(float(blockDim.x) / float(defBlockDim.x)));

        // If extra resources over on x axis, put them on the z axis
        float blocksOver = float(totalThreadsPerBlock) / float(gridDim.x * blockDim.x);
        blockDim.z = clampf(int(std::floor(blocksOver)), 1, p.table.grid[i].sizeZ - ghostCells);
        gridDim.z = int(std::ceil(float(p.table.grid[i].sizeZ - ghostCells) / float(blockDim.z)));

        gridDim.y = 1;

        int blocksNeeded = gridDim.x * gridDim.y * gridDim.z;

        p.dataLaunchGround[i].gridDimX = gridDim.x;
        p.dataLaunchGround[i].gridDimY = gridDim.y;
        p.dataLaunchGround[i].gridDimZ = gridDim.z;
        p.dataLaunchGround[i].blockDimX = blockDim.x;
        p.dataLaunchGround[i].blockDimY = blockDim.y;
        p.dataLaunchGround[i].blockDimZ = blockDim.z;
    }
}

__global__ void setSimGridIndices(gridTable p, int level)
{
    gridData& grid = p.grid[level];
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
                int idx = getIdx(grid, nX, y, nZ);
                int idxG = nX + nZ * grid.sizeX;

                //{
                //    bool ch = false;
                //    if (hasChild(p, level)) ch = isInChild(p.grid[level + 1], nX, y, nZ);
                //    printf("Grid: %i, x %i y %i z %i, idx %i, idxG %i, hasChild: %i, inChild: %i\n", level, nX, y, nZ, idx, idxG, int(hasChild(p, level)), int(ch));
                //}
                if (hasChild(p, level))
                {
                    const gridData& child = p.grid[level + 1];


                    if (isInChild(child, nX, nZ))
                    {
                        p.grid[level].indices[idx] = -1;
                        if (level == 1 && nZ == 5 && nX == 5)
                        {
                            printf("%i %i %i %i %i, inChild: %i, idxBefore: %i\n", level, x, y, z, idx, isInChild(child, nX, nZ));
                        }
                        if (y == 0) p.grid[level].indicesGround[idxG] = -1;
                        continue;
                    }

                    const float invResD = 1.0f / float(child.resDecrease);
                    const int zOffset = child.offsetZ + 1;
                    const int zSize = (child.sizeZ * invResD) - 2;
                    const int xSize = (child.sizeX * invResD) - 2;
                    bool atZ = nZ >= zOffset && nZ < zOffset + zSize; // At a valid z slice where removal could happen

                    // With z removal we look how many rows on the z axis we already skipped, accounting for ghost cells also being valid indices
                    const int zRemoval = clampf(nZ - zOffset, 0, zSize) * xSize * grid.sizeY; // Can use parentY because: childY / resDecrease = parentY
                    const int zRemovalGround = clampf(nZ - zOffset, 0, zSize) * xSize;
                    const int yRemoval = atZ ? y * xSize : 0;
                    // With x removal we count the extra indices that still remain on the curremt row
                    const int xRemoval = atZ ? clampf(nX - (child.offsetX + 1), 0, xSize) : 0;

                    p.grid[level].indices[idx] = idx - zRemoval - yRemoval - xRemoval;
                    if (y == 0) p.grid[level].indicesGround[idxG] = idxG - zRemovalGround - xRemoval;
                }
                else
                {
                    p.grid[level].indices[idx] = idx;
                    if (y == 0) p.grid[level].indicesGround[idxG] = idxG;
                }
            }
        }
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
