#include "simulating/tracing.h"

#include "config.hpp"
#include "utils.cuh"
#include "geometry.hpp"
#include "cloud_hub.hpp"
#include "new_input.hpp"
#include "camera.hpp"

#include <algorithm>

tracing::~tracing() { }

void tracing::init()
{		
	// Set grid bounds
	fullGridMin = glm::vec3(0, 0, 0) * m_params.table.grid[0].voxelSize;
	fullGridMax = fullGridMin + glm::vec3(m_params.table.grid[0].sizeX, m_params.table.grid[0].sizeY, m_params.table.grid[0].sizeZ) * m_params.table.grid[0].voxelSize;
    updateGridsBounds(false);
	resetTraceGridVoxels(true);
}

void tracing::resetTraceGridVoxels(bool value)
{
    for (int i = 0; i < m_params.table.grids; i++)
    {
        std::fill_n(m_gridVoxels[i].begin(), m_params.table.grid[i].size * sizeof(bool), value);
    }
}

void tracing::showVoxelsWithValue(const int gridIdx, const float* array, const float value, showSettings settings)
{
	const bool below = settings & BELOW;
	const bool equal = settings & EQUAL;
	const bool above = settings & ABOVE;

	for (int i = 0; i < m_params.table.grid[gridIdx].size; i++)
	{
		const float valueArray = array[i];
		if (below && valueArray < value)
		{
			m_gridVoxels[gridIdx][i] = true;
		}
		if (equal && valueArray == value)
		{
            m_gridVoxels[gridIdx][i] = true;
		}
		if (above && valueArray > value)
		{
            m_gridVoxels[gridIdx][i] = true;
		}
	}
}

// If ground, you have to convert the index to sky index using ground height
void tracing::setVoxelValue(const int gridIdx, const int index, const bool value)
{
    m_gridVoxels[gridIdx][index] = value;
}

glm::vec3 nextClosestFace(glm::vec3 input, glm::vec3 stepSign, float voxSize)
{
    return (glm::ceil(input / voxSize) - stepSign) * voxSize; // Map to integer, ceil remove stepSign and map back
}
glm::vec3 prevClosestFace(glm::vec3 input, glm::vec3 stepSign, float voxSize)
{
    return (glm::floor(input / voxSize) + stepSign) * voxSize; // Map to integer, floor remove stepSign and map back
}

int tracing::getGridAtPos(glm::vec3 pos, bool showGhostCells)
{
    int lastGrid = -1;
    float removeGhostOffset = 0.0f;
    for (int i = 0; i < m_params.table.grids; i++)
    {
        // Current grid bounds include ghost cells, but if wanting to not show ghost cells and instead want to show the parents,
        // We have to remove offset from the bounds
        if (i != 0) removeGhostOffset = !showGhostCells ? m_params.table.grid[i - 1].voxelSize : 0.0f;

        if (pos.x < (m_gridMax[i].x - removeGhostOffset) && pos.x >= (m_gridMin[i].x + removeGhostOffset) &&
            pos.y < (m_gridMax[i].y) && pos.y >= (m_gridMin[i].y) && // y does not need offset
            pos.z < (m_gridMax[i].z - removeGhostOffset) && pos.z >= (m_gridMin[i].z + removeGhostOffset))
        {
            lastGrid = i;
        }
        else break;
    }
    return lastGrid;
}

glm::ivec3 tracing::getCoordsAtPos(int curGrid, glm::vec3 pos)
{
    // First remove offset
    pos -= m_gridMin[curGrid];
    // Now we can scale back
    pos /= m_params.table.grid[curGrid].voxelSize;
    // Floor and we got our coordinates
    return glm::ivec3(glm::floor(pos));
}

bool tracing::getVoxelAtMouse(glm::ivec3& coords, int& curGrid, bool ghostCells)
{
    glm::vec3 O{};
    glm::vec3 D{};
    glm::vec3 rD{};
    glm::vec3 pos{};
    std::vector<int> gridsIntersected;
    int prevGridIdx = -1;

    O = CloudHub.CameraObj().getCamPos();
    D = mouseRayDirection(CloudHub.InputObj().getMousePos(),
                          CloudHub.CameraObj().getCamRot(),
                          CloudHub.CameraObj().getCamProjection());
    // Safely set the reciprocal
    rD = glm::vec3(D.x == 0.0f ? 0.0f : 1.0f / D.x, D.y == 0.0f ? 0.0f : 1.0f / D.y, D.z == 0.0f ? 0.0f : 1.0f / D.z);

    float t = 0.0f;

    // If ray is NOT in the grid
    if (!(O.x >= fullGridMin.x && O.x <= fullGridMax.x && O.y >= fullGridMin.y && O.y <= fullGridMax.y && O.z >= fullGridMin.z && O.z <= fullGridMax.z))
    {
        t = intersectGrid(D, O, rD) + 0.005f;
        if (t > 1e33f) return false;  // Did not intersect grid at all
    }   

    // Lambda to calculate the shortest distance to the closest face.
    auto closestT = [&](const glm::vec3& pos, float voxelSize)
        {
            float tOut = 1e32f;
            for (int i = 0; i < 3; i++) // For each axis
            {
                if (D[i] == 0.0f) continue; // If current axis direction is 0.0f, we skip
                const float faceMin = std::floor(pos[i] / voxelSize) * voxelSize;
                const float currentFace = D[i] > 0.0f ? faceMin + voxelSize : faceMin;
                tOut = std::min(tOut, (currentFace - O[i]) / D[i]);
            }
            return tOut;
        };

    
    // Start tracing through the grid
    int maxChecks = 0;
    while (1)
    {
        maxChecks++;
        if (maxChecks > 10000) return false;

        pos = O + D * t;

        // Funky way of making sure position is inside grid
        if (glm::any(glm::lessThan(pos, fullGridMin)) || glm::any(glm::greaterThanEqual(pos, fullGridMax))) return false;

        curGrid = getGridAtPos(pos, ghostCells);
        if (curGrid < 0) return false;
        const gridData& grid = m_params.table.grid[curGrid];

        coords = getCoordsAtPos(curGrid, pos);


        if (!isOutside(grid, coords.x, coords.y, coords.z))
        {
            const int idx = grid.indicesCPU[getIdx(grid, coords.x, coords.y, coords.z)] + grid.idxOffset;
            if (idx >= grid.idxOffset && m_gridVoxels[curGrid][idx - grid.idxOffset])
            {
                return true;
            }
        }

        t = closestT(pos, grid.voxelSize) + 0.005f;
    }
}

float tracing::intersectGrid(glm::vec3 dir, glm::vec3 origin, glm::vec3 recDir)
{
	// test if the ray intersects the cube

	glm::vec3 gridBounds[2] = { fullGridMin, fullGridMax };

	// Code from template IGAD version 3, IGAD/NHTV/UU - Jacco Bikker - 2006-2022
	const int signx = dir.x < 0, signy = dir.y < 0, signz = dir.z < 0;
	float tmin = (gridBounds[signx].x - origin.x) * recDir.x;
	float tmax = (gridBounds[1 - signx].x - origin.x) * recDir.x;
	const float tymin = (gridBounds[signy].y - origin.y) * recDir.y;
	const float tymax = (gridBounds[1 - signy].y - origin.y) * recDir.y;
	if (tmin > tymax || tymin > tmax) return 1e34f;
	tmin = std::max(tmin, tymin), tmax = std::min(tmax, tymax);
	const float tzmin = (gridBounds[signz].z - origin.z) * recDir.z;
	const float tzmax = (gridBounds[1 - signz].z - origin.z) * recDir.z;
	if (tmin > tzmax || tzmin > tmax) return 1e34f;
	if ((tmin = std::max(tmin, tzmin)) > 0) return tmin;	

	return 1e34f;
}

void tracing::updateGridsBounds(bool gCells)
{
    m_gridMin.clear();
    m_gridMax.clear();
    m_gridVoxels.clear();
    float prevVoxSize = 0.0f;
    glm::vec3 min{ 0.0f, 0.0f, 0.0f };
    for (int i = 0; i < m_params.table.grids; i++)
    {
        // Loop over grid and add each offset of previous grid to it
        const gridData& grid = m_params.table.grid[i];

        int ghostOffset = 0;
        int ghostOffsetChild = 0;
        //if (i != 0 && !gCells) ghostOffset = 1;
        //if (i != 0 && !gCells) ghostOffsetChild = grid.resDecrease;

        // (Previous minimum, so we can start at 0,0,0 of this grid) + current offset * previous voxelsize which goes together with this offset
        min = min + glm::vec3(grid.offsetX + ghostOffset, 0.0f, grid.offsetZ + ghostOffset) * prevVoxSize;
        // The max is simply the minimum plus the current size
        glm::vec3 max = glm::vec3(grid.sizeX - ghostOffsetChild, grid.sizeY, grid.sizeZ - ghostOffsetChild) * grid.voxelSize + min;
        prevVoxSize = grid.voxelSize;
        m_gridMin.push_back(min);
        m_gridMax.push_back(max);
        m_gridVoxels.push_back(std::vector<bool>(grid.size));
    }
}
