#pragma once 
#include <glm/glm.hpp>
#include <vector>
struct simParams;

class tracing
{
public:

	enum showSettings
	{
		BELOW = 1, EQUAL = 2, ABOVE = 4
	};

	tracing(const simParams& params) : m_params(params) {}
	~tracing();

	void init();
	void resetTraceGridVoxels(bool value = false);
	void showVoxelsWithValue(const int gridIdx, const float* array, const float value, showSettings settings);
	void setVoxelValue(const int gridIdx, const int index, const bool value);
	int getGridAtPos(glm::vec3 pos, bool showGhostCells);
	glm::ivec3 getCoordsAtPos(int curGrid, glm::vec3 pos);

	// Get the voxel coordinate at the mouse, also returns which grid
	bool getVoxelAtMouse(glm::ivec3& coords, int& grid, bool includeGhostCells);

	// Check if the ray will intersect the grid at all, using direction, origin and reciprocal direction (1/D)
	float intersectGrid(glm::vec3 dir, glm::vec3 origin, glm::vec3 recDir);

	// If including ghost cells, the parent cells on top of it will be excluded
	void updateGridsBounds(bool includeGhostCells);

private:

	std::vector<std::vector<bool>> m_gridVoxels;
	glm::vec3 fullGridMin{};
	glm::vec3 fullGridMax{};
	const simParams& m_params;
	std::vector<glm::vec3> m_gridMin;
	std::vector<glm::vec3> m_gridMax;
};

