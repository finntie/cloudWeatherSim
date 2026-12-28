#pragma once

#include "utils.cuh"

class setupMenu
{
public:

	setupMenu() = default;
	~setupMenu() = default;

	void initialize();

	void update();

	// Returns true if grid is confirmed
	bool setupPanel();

	simParams* confirmParam();

private:

	bool gridCreationPanel();
	
	// Add new grid resolution inside the current grid
	void addResolution(int resolutionDecrease, int x, int z, int _offsetX, int _offsetZ);
	void recalcSize();

	void drawGrids();

	int getMinimumSize(int i);


	// Own params, not connected to other systems
	simParams m_params;


};