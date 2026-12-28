#include "simulating/setup_menu.hpp"

#include "cloud_hub.hpp"
#include "camera.hpp"

#include "rendering/render_hub.hpp"
#include "rendering/shapes_gl.hpp"
#include "rendering/colors.hpp"

#include <imgui/imgui.h>
#include <glm/glm.hpp>

void setupMenu::initialize()
{
	// Set camera pos and rotation
	CloudHub.CameraObj().setCamPos(glm::vec3(0, 100, 0));
	CloudHub.CameraObj().setCamRot(glm::angleAxis(glm::radians(89.99f), glm::vec3(-1, 0, 0)));

	// Start with 1 grid
	m_params = simParams::create(64.0f, 64, 64, 64);
}

void setupMenu::update()
{


	drawGrids();

}

bool setupMenu::setupPanel()
{
	return gridCreationPanel();
}

simParams* setupMenu::confirmParam()
{
	// Allocated CPU data
	for (int i = 0; i < m_params.table.grids; i++)
	{
		gridData& grid = m_params.table.grid[i];
		grid.indicesCPU = new int[grid.sizeX * grid.sizeY * grid.sizeZ];
		grid.indicesGroundCPU = new int[grid.sizeX * grid.sizeZ];

		// And calculate their indices
		for (int z = 0; z < grid.sizeZ; z++)
		{
			for (int y = 0; y < grid.sizeY; y++)
			{
				for (int x = 0; x < grid.sizeX; x++)
				{
					 getIdxWithChild(m_params.table, i, x, y, z, grid.indicesCPU[getIdx(grid, x, y, z)], grid.indicesGroundCPU[x + z * grid.sizeX]);
				}
			}
		}
	}

	return &m_params;
}

bool setupMenu::gridCreationPanel()
{
	// Confirming
	bool canConfirm = true; // I can't 
	{
		// First needing to do some checks. 
		// Resolution check
		float vSize = m_params.table.grid[0].voxelSize;
		for (int i = 1; i < m_params.table.grids; i++) vSize /= m_params.table.grid[i].resDecrease;
		if (vSize < 1.0f)
		{
			canConfirm = false;
			ImGui::Text("Can not confirm the grid: Voxelsize would be below 1.0 at the lowest resolution");
		}
		// TODO: Maybe more checks if they can not be checked earlier?
		else
		{
			ImGui::Text(" ");
		}
	}

	ImGui::BeginDisabled(!canConfirm);
	if (ImGui::Button("Confirm Grid"))
	{
		ImGui::EndDisabled();

		// Do last checks
		recalcSize();
		// Set resolution decrease on all extra table.grids to -1 to indicate its not valid
		for (int i = m_params.table.grids; i < MAXGRIDRESOLUTIONS; i++) m_params.table.grid[i].resDecrease = -1; 
		return true;
	}
	ImGui::EndDisabled();

	ImGui::Dummy(ImVec2(32, 32));

	ImGui::DragFloat("Main Resolution", &m_params.table.grid[0].voxelSize, 1.0f, 1.0f, 1024.0f, "%.1f", ImGuiSliderFlags_ClampOnInput);

	// Check if possible to add new grid (we start with 1 always)
	if (m_params.table.grids < MAXGRIDRESOLUTIONS && m_params.table.grids > 0)
	{
		int resDec = 2, sizeX = 32, sizeZ = 32, offsetX = 1, offsetZ = 1;
		bool valid = true;
		{
			int parentRegion = m_params.table.grids == 1 ? 2 : 2 * m_params.table.grid[m_params.table.grids - 1].resDecrease + 2; // For main grid only 2 else, All parent ghost cells plus 2 extra cells
			sizeX = std::min(sizeX, (m_params.table.grid[m_params.table.grids - 1].sizeX - parentRegion) * resDec);
			sizeZ = std::min(sizeZ, (m_params.table.grid[m_params.table.grids - 1].sizeZ - parentRegion) * resDec);
		}
		// Make sure it is dividible
		sizeX -= sizeX % resDec;
		sizeZ -= sizeZ % resDec;
		
		// Resolution check
		float vSize = m_params.table.grid[0].voxelSize;
		for (int i = 1; i < m_params.table.grids; i++) vSize /= m_params.table.grid[i].resDecrease;
		vSize /= resDec;

		// Size has to support 'resDec' on both sides for the ghost cells, plus at least 'resDec' as inner cells
		if (sizeX < resDec * 2 + resDec || sizeZ < resDec * 2 + resDec)
		{
			valid = false;
			ImGui::Text("Can not create new grid: New grid can not fit in the parent grid");
		}
		else if (vSize < 1.0f)
		{
			valid = false;
			ImGui::Text("Can not create new grid: Resolution too big; size per voxel too small");
		}
		else
		{
			ImGui::Text(" ");
		}

		// Make the grid be as much in between
		if (valid)
		{
			// Divide the total space we have by 2, which becomes our offset
			offsetX = (m_params.table.grid[m_params.table.grids - 1].sizeX - sizeX / resDec) / 2;
			offsetZ = (m_params.table.grid[m_params.table.grids - 1].sizeZ - sizeZ / resDec) / 2;
		}
		ImGui::BeginDisabled(!valid);
		if (ImGui::Button("Add Grid"))
		{
			addResolution(resDec, sizeX, sizeZ, offsetX, offsetZ);
		}
		ImGui::EndDisabled();
	}

	
	for (int i = 0; i < m_params.table.grids; i++)
	{
		char b[32];
		snprintf(b, sizeof(b), "Grid %i", i);
		bool showImGui = false;
		// Use bool so logic can continue without showing UI
		if (ImGui::TreeNode(b)) showImGui = true;

		if (showImGui) ImGui::Text("Size of the grid");
		int maxSizeX = 1024;
		int maxSizeZ = 1024;
		int minSize = getMinimumSize(i);
		//if (i != 0) minSize = m_params.table.grid[i].resDecrease * 2 + m_params.table.grid[i].resDecrease * 2; // Ghost cells on both sides plus at least 2 in the middle
		//if (m_params.table.grids > i + 1) minSize += 2; // Add minimum size of child to main grid
		//int tooLittle = minSize % m_params.table.grid[i].resDecrease; // Check if we come short to correctly apply offset
		//if (tooLittle != 0) minSize += m_params.table.grid[i].resDecrease - tooLittle; // Make sure it has correct offset
		// If at i == 0, we just need 1 grid space, but further inside, we need room for ghost cells and one extra space 
		int sizeDifferenceChild = i <= 1 ? 2 : (m_params.table.grid[i - 1].resDecrease + 1) * 2;

		// x
		if (i != 0) maxSizeX = (m_params.table.grid[i - 1].sizeX - sizeDifferenceChild) * m_params.table.grid[i].resDecrease;
		snprintf(b, sizeof(b), "Size X ##%i", i);
		if (showImGui) ImGui::SliderInt(b, &m_params.table.grid[i].sizeX, minSize, maxSizeX, "%d", ImGuiSliderFlags_ClampOnInput);
		m_params.table.grid[i].sizeX -= m_params.table.grid[i].sizeX % m_params.table.grid[i].resDecrease;
		m_params.table.grid[i].sizeX = std::max(m_params.table.grid[i].sizeX, minSize);

		// y
		if (i == 0)
		{
			snprintf(b, sizeof(b), "Size Y ##%i", i);
			if (showImGui) ImGui::SliderInt(b, &m_params.table.grid[i].sizeY, 1, 1024, "%d", ImGuiSliderFlags_ClampOnInput);
		}

		// z
		if (i != 0) maxSizeZ = (m_params.table.grid[i - 1].sizeZ - sizeDifferenceChild) * m_params.table.grid[i].resDecrease;
		snprintf(b, sizeof(b), "Size Z ##%i", i);
		if (showImGui) ImGui::SliderInt(b, &m_params.table.grid[i].sizeZ, minSize, maxSizeZ, "%d", ImGuiSliderFlags_ClampOnInput);
		m_params.table.grid[i].sizeZ -= m_params.table.grid[i].sizeZ % m_params.table.grid[i].resDecrease;
		m_params.table.grid[i].sizeZ = std::max(m_params.table.grid[i].sizeZ, minSize);

		if (i != 0)
		{
			int maxResDecrease = 8;
			float vSize = m_params.table.grid[0].voxelSize;
			// Apply all division except this one and check at which value voxelsize would go below 1
			for (int j = 1; j < m_params.table.grids; j++) if (i != j) vSize /= m_params.table.grid[j].resDecrease;
			maxResDecrease = std::min(8, std::max(2, int(std::floor(vSize))));

			snprintf(b, sizeof(b), "Resolution Increase ##%i", i);
			if (showImGui) ImGui::SliderInt(b, &m_params.table.grid[i].resDecrease, 2, maxResDecrease, "%d", ImGuiSliderFlags_ClampOnInput);

			// Calculate new size per voxel
			float curVoxelSize = m_params.table.grid[0].voxelSize;
			for (int j = 1; j <= i; j++) curVoxelSize /= m_params.table.grid[j].resDecrease;
			snprintf(b, sizeof(b), "Size per voxel will be: %f", curVoxelSize);
			if (showImGui) ImGui::Text(b);


			// Offset
			// If at i == 1, we just need 1 grid space, but further inside, we need room for ghost cells and one extra space 
			int offsetDifferenceChild = i == 1 ? 1 : m_params.table.grid[i - 1].resDecrease + 1;
			int minOffset = offsetDifferenceChild;
			int maxOffsetX = m_params.table.grid[i - 1].sizeX - (m_params.table.grid[i].sizeX / m_params.table.grid[i].resDecrease) - offsetDifferenceChild;
			int maxOffsetZ = m_params.table.grid[i - 1].sizeZ - (m_params.table.grid[i].sizeZ / m_params.table.grid[i].resDecrease) - offsetDifferenceChild;
			// If too small, resize the grid
			if (maxOffsetX < minOffset) m_params.table.grid[i].sizeX = std::min(m_params.table.grid[i].sizeX, maxSizeX), maxOffsetX = minOffset;
			if (maxOffsetZ < minOffset) m_params.table.grid[i].sizeZ = std::min(m_params.table.grid[i].sizeZ, maxSizeZ), maxOffsetZ = minOffset;
			snprintf(b, sizeof(b), "Offset X ##%i", i);
			if (showImGui) ImGui::SliderInt(b, &m_params.table.grid[i].offsetX, minOffset, maxOffsetX, "%d", ImGuiSliderFlags_ClampOnInput);
			snprintf(b, sizeof(b), "Offset Z ##%i", i);
			if (showImGui) ImGui::SliderInt(b, &m_params.table.grid[i].offsetZ, minOffset, maxOffsetZ, "%d", ImGuiSliderFlags_ClampOnInput);
			// Clamp values
			m_params.table.grid[i].offsetX = std::max(minOffset, std::min(m_params.table.grid[i].offsetX, maxOffsetX));
			m_params.table.grid[i].offsetZ = std::max(minOffset, std::min(m_params.table.grid[i].offsetZ, maxOffsetZ));


			if (showImGui && ImGui::Button("Remove Grid"))
			{
				// Move table.grid over by 1
				for (int j = i; j < m_params.table.grids; j++)
				{
					m_params.table.grid[j] = m_params.table.grid[j + 1];
					m_params.dataLaunch[j] = m_params.dataLaunch[j + 1];
				}
				m_params.table.grids--;
				recalcSize();
				// No need to reset the last index, that table.grid will be overwritten when creating a new grid
			}
		}
		if (showImGui) ImGui::TreePop();

	}
	return false;
}

void setupMenu::addResolution(int resolutionDecrease, int x, int z, int _offsetX, int _offsetZ)
{

	// TODO: add more checks
	int invalid = 0;

	if (m_params.table.grids == 0) invalid = 1;
	if (m_params.table.grids >= MAXGRIDRESOLUTIONS) invalid = 2;

	if (invalid == 0)
	{
		// New size must be dividible with the resolution Decrease so its alligned correctly
		if (x % resolutionDecrease != 0) invalid = 3;
		else if (z % resolutionDecrease != 0) invalid = 3;
		// Room for 'Ghost' cells (or the relaxation zone)
		else if (x <= resolutionDecrease * 2) invalid = 4;
		else if (z <= resolutionDecrease * 2) invalid = 4;
		// The new size cant be bigger than the parent size, leaving at least 2 spaces on both sides
		else if (x / resolutionDecrease - 2 < 0 || z / resolutionDecrease - 2 < 0) invalid = 5;
	}


	if (invalid == 0)
	{
		m_params.table.grid[m_params.table.grids].resDecrease = resolutionDecrease;
		m_params.table.grid[m_params.table.grids].sizeX = x;
		m_params.table.grid[m_params.table.grids].sizeZ = z;
		m_params.table.grid[m_params.table.grids].sizeY = m_params.table.grid[m_params.table.grids - 1].sizeY * resolutionDecrease; // For now we increases Y size, TODO: y size always stay the same resolution. 
	}

	// Resolution check and set
	float vSize = m_params.table.grid[0].voxelSize;
	for (int i = 1; i < m_params.table.grids + 1; i++)
	{
		vSize /= m_params.table.grid[i].resDecrease;
		m_params.table.grid[i].voxelSize = vSize;
	}
	if (vSize < 1.0f) invalid = 6;

	if (invalid == 0 && (_offsetX == 0 || _offsetZ == 0 ||
		_offsetX >= m_params.table.grid[m_params.table.grids - 1].sizeX - (x / resolutionDecrease) ||
		_offsetZ >= m_params.table.grid[m_params.table.grids - 1].sizeZ - (z / resolutionDecrease))) invalid = 7;

	if (invalid == 0)
	{
		m_params.table.grid[m_params.table.grids].offsetX = _offsetX;
		m_params.table.grid[m_params.table.grids].offsetZ = _offsetZ;

		m_params.table.grids++;

		// Recalculate every size including this one
		recalcSize();
	}

	// Switch on error
	switch (invalid)
	{
	case 1:
		printf("CLOUDLIB WARNING: addResolution(): grid was not created yet, make sure to use the 'create()' function first\n");
		break;
	case 2:
		printf("CLOUDLIB WARNING: addResolution(): unable to add another resolution, max resolutions reached\n");
		break;
	case 3:
		printf("CLOUDLIB WARNING: addResolution(): Size xz is not dividible with previous grid, causing remaining cells\n");
		break;
	case 4:
		printf("CLOUDLIB WARNING: addResolution(): Size xz is not large enough for a relaxation zone\n");
		break;
	case 5:
		printf("CLOUDLIB WARNING: addResolution(): New grid is too big\n");
		break;
	case 6:
		printf("CLOUDLIB WARNING: addResolution(): Too many resolution decreases, resolution is too small\n");
		break;
	case 7:
		printf("CLOUDLIB WARNING: addResolution(): The offset of the new grid is invalid\n");
		break;
	default:
		break;
	}
}

// Re-calculate the size of the grid
void setupMenu::recalcSize()
{
	m_params.table.totalSize = 0;
	m_params.table.totalGroundSize = 0;
	m_params.table.totalYSize = 0;
	for (int i = 0; i < m_params.table.grids; i++)
	{
		int nextSizeX = i + 1 < m_params.table.grids ? m_params.table.grid[i + 1].sizeX / m_params.table.grid[i + 1].resDecrease : 0;
		int nextSizeZ = i + 1 < m_params.table.grids ? m_params.table.grid[i + 1].sizeZ / m_params.table.grid[i + 1].resDecrease : 0;

		// First set Y since that is also done automatically
		if (i != 0) m_params.table.grid[i].sizeY = m_params.table.grid[i - 1].sizeY * m_params.table.grid[i].resDecrease; // For now we increases Y size, TODO: y size always stay the same resolution. 

		// Size is current size - child size (- 2 for overlap with ghost cells)
		m_params.table.grid[i].size = m_params.table.grid[i].sizeX * m_params.table.grid[i].sizeY * m_params.table.grid[i].sizeZ - (std::max(nextSizeX - 2, 0) * std::max(nextSizeZ - 2, 0)) * m_params.table.grid[i].sizeY;
		m_params.table.grid[i].idxOffset = m_params.table.totalSize; // Offset is current totalsize (its ok, since we reset it before the loop)
		m_params.table.totalSize += m_params.table.grid[i].size;

		m_params.table.grid[i].sizeGround = m_params.table.grid[i].sizeX * m_params.table.grid[i].sizeZ - (std::max(nextSizeX - 2, 0) * std::max(nextSizeZ - 2, 0));
		m_params.table.grid[i].idxOffsetGround = m_params.table.totalGroundSize;
		m_params.table.totalGroundSize += m_params.table.grid[i].sizeGround;

		m_params.table.grid[i].idxOffsetY = m_params.table.totalYSize;
		m_params.table.totalYSize += m_params.table.grid[i].sizeY;

		if (i != 0) m_params.table.grid[i].voxelSize = m_params.table.grid[i - 1].voxelSize / m_params.table.grid[i].resDecrease;
	}
}

void setupMenu::drawGrids()
{
	if (m_params.table.grids == 0) return;

	float resDec = 1.0f;
	float prevResDec = 1.0f;
	float offsetPrevX = 0.0f;
	float offsetPrevZ = 0.0f;
	for (int i = 0; i < m_params.table.grids; i++)
	{
		prevResDec = resDec;
		resDec *= m_params.table.grid[i].resDecrease; // Total resolution decrease

		offsetPrevX += m_params.table.grid[i].offsetX / prevResDec;
		offsetPrevZ += m_params.table.grid[i].offsetZ / prevResDec;

		for (float x = 0; x <= m_params.table.grid[i].sizeX; x++)
		{
			float posX = (x / resDec) + offsetPrevX;
			float minPosZ = offsetPrevZ;
			float maxPosZ = m_params.table.grid[i].sizeZ / resDec + offsetPrevZ;

			bool drawFullBlue = x <= m_params.table.grid[i].resDecrease || x >= m_params.table.grid[i].sizeX - m_params.table.grid[i].resDecrease;
			float bluePart = float(m_params.table.grid[i].resDecrease) / resDec;

			if (i == 0) drawFullBlue = false, bluePart = 0.0f;

			if (drawFullBlue)
			{
				CloudHub.CloudRender().shapesGLObj().AddLine(glm::vec3(posX, i * 0.01f, minPosZ), glm::vec3(posX, i * 0.01f, maxPosZ), Colors::BlueA);
			}
			else
			{
				// Draw line in 3 parts to surround the white part with blue
				CloudHub.CloudRender().shapesGLObj().AddLine(glm::vec3(posX, i * 0.01f, minPosZ), glm::vec3(posX, i * 0.01f, minPosZ + bluePart), Colors::BlueA);
				CloudHub.CloudRender().shapesGLObj().AddLine(glm::vec3(posX, i * 0.01f, minPosZ + bluePart), glm::vec3(posX, i * 0.01f, maxPosZ - bluePart), Colors::WhiteA);
				CloudHub.CloudRender().shapesGLObj().AddLine(glm::vec3(posX, i * 0.01f, maxPosZ - bluePart), glm::vec3(posX, i * 0.01f, maxPosZ), Colors::BlueA);
			}

		}

		for (float z = 0; z < m_params.table.grid[i].sizeZ; z++)
		{
			float posZ = (z / resDec) + offsetPrevZ;
			float minPosX = offsetPrevX;
			float maxPosX = m_params.table.grid[i].sizeX / resDec + offsetPrevX;

			bool drawFullBlue = z <= m_params.table.grid[i].resDecrease || z >= m_params.table.grid[i].sizeZ - m_params.table.grid[i].resDecrease;
			float bluePart = float(m_params.table.grid[i].resDecrease) / resDec;

			if (i == 0) drawFullBlue = false, bluePart = 0.0f;

			if (drawFullBlue)
			{
				CloudHub.CloudRender().shapesGLObj().AddLine(glm::vec3(minPosX, i * 0.01f, posZ), glm::vec3(maxPosX, i * 0.01f, posZ), Colors::BlueA);
			}
			else
			{
				// Draw line in 3 parts to surround the white part with blue
				CloudHub.CloudRender().shapesGLObj().AddLine(glm::vec3(minPosX, i * 0.01f, posZ), glm::vec3(minPosX + bluePart, i * 0.01f, posZ), Colors::BlueA);
				CloudHub.CloudRender().shapesGLObj().AddLine(glm::vec3(minPosX + bluePart, i * 0.01f, posZ), glm::vec3(maxPosX - bluePart, i * 0.01f, posZ), Colors::WhiteA);
				CloudHub.CloudRender().shapesGLObj().AddLine(glm::vec3(maxPosX - bluePart, i * 0.01f, posZ), glm::vec3(maxPosX, i * 0.01f, posZ), Colors::BlueA);
			}
		}
	}



}

int setupMenu::getMinimumSize(int i)
{
	int minSize = 4;

	// For each child with ghost cells, add at least 2 for the ghost cells and 2 for the interior.
	if (i != 0) minSize = m_params.table.grid[i].resDecrease * 2 + m_params.table.grid[i].resDecrease * 2;

	// Loop over all child from small to big and check minimum size for each one
	float prevChildSize = 0.0f;
	for (int j = m_params.table.grids - 1; j > i; j--)
	{
		float childMinSize = float(4 * m_params.table.grid[j].resDecrease); // Min size is ghost cells + 2 interior cells
		int ghostCells = 2 * m_params.table.grid[j].resDecrease; // Ghost cells on both sides 
		// Min size is size of the previous child + ghost cells + 2 extra
		// Then we need to grab the biggest one
		childMinSize = std::max(childMinSize, ghostCells + prevChildSize + 2);

		// Divide by resolution decrease to go to the parent
		prevChildSize = std::ceil(childMinSize / m_params.table.grid[j].resDecrease);
	}
	minSize = int(prevChildSize);
	minSize += minSize == 0 ? 4 : 2; // Add blank cells (if empty/no child, we set the default interior to be 4)
	if (i != 0) minSize += 2 * m_params.table.grid[i].resDecrease; // Add ghost cells

	int tooLittle = minSize % m_params.table.grid[i].resDecrease; // Check if we come short to correctly apply offset
	if (tooLittle != 0) minSize += m_params.table.grid[i].resDecrease - tooLittle; // Make sure it has correct offset

	return minSize;
}
