"""
Ava Trento
DS2500 Final Project

Analyzing drug related deaths in the state of Connecticut
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

PRESCRIPTION_FILE = "Prescription_Monitoring_Program.csv"
DRUG_FILE = "Accidental_Drug_Related_Deaths.csv"

# coordinate boundaries for Connecticut
MINLONG = -73.73
MAXLONG = -71.79
MINLAT = 40.98
MAXLAT = 42.06

# grid dimensions
WIDTH = 200
HEIGHT = 150

def assign_grid_cell(row):
    """
    Function: assign_grid_cell
    Parameters: row of the dataframe
    Does: assigns a grid cell (row/ col index) to a given latitude and longitude
    Return: tuple
    """
    if (MAXLONG - MINLONG) != 0 and (MAXLAT - MINLAT) != 0:
        norm_long = (row["long"] - MINLONG) / (MAXLONG - MINLONG)
        norm_lat = (row["lat"] - MINLAT) / (MAXLAT - MINLAT)
        col = int(round(norm_long * (WIDTH - 1)))
        row_idx = int(round((1 - norm_lat) * (HEIGHT - 1)))
        return row_idx, col

def build_color_grid(deaths_per_cell):
    """
    Function: build_color_grid
    Parameters:
        deaths_per_cell (dataframe)
    Does: Creates a RGB color grid representing the intensity of drug-related deaths across Connecticut.
    Uses a colormap and normalizes the number of deaths so each grid cell in the output corresponds to the
    number of deaths in a geographic location in the state.
    Return:
        tuple - color_grid (2D array of RGB representing the heat map/ death density)
                cmap (colormap instance used for plotting)
                norm (normalization instance for scaling values to the colormap)
    """
    # initialize white
    color_grid = np.full((HEIGHT, WIDTH, 3), [1, 1, 1], dtype = float)

    max_deaths = deaths_per_cell["total_deaths"].max()
    min_deaths = deaths_per_cell["total_deaths"].min()
    # create a colormap
    cmap = cm.plasma
    # create a normalization instance to scale data to the colormap
    norm = Normalize(vmin = min_deaths, vmax = max_deaths)

    # iterate through each grid cell
    for index, row in deaths_per_cell.iterrows():
        grid_row, grid_col = row["grid_cell"]
        # total number of deaths in the grid cell
        death_count = row["total_deaths"]
        # check if each grid cell is within the state boundaries
        if 0 <= grid_row < HEIGHT and 0 <= grid_col < WIDTH and max_deaths > 0:
            # find the color corresponding to the death count
            color = cmap(norm(death_count))
            # assign only the RGB values to the color grid
            color_grid[grid_row, grid_col] = color[:3]

    return color_grid, cmap, norm

def plot_death_map(color_grid, cmap, norm, year, coords, filename= None):
    """
    Function: plot_death_map
    Parameters:
        color_grid (2D array of RGB representing the heat map/ death density)
        cmap (colormap instance for coloring)
        norm (normalization instance for scaling values)
        year (year to display in the plot title)
        coords (list/ tuple of coordinates [min_long, max_long, min_lat, max_lat] used for the
            geographic extent of the plot
        filename (optional str: if provided, saves the plot to this filename)

    Does: Creates and displays a heatmap of drug-related deaths across Connecticut for the given
        year, with color scaling based on death counts
    Return:
        nothing
    """
    # create a figure and axes object, plot the RGB grid
    fig, ax = plt.subplots(figsize = (8, 6))
    ax.imshow(color_grid, origin = "upper", extent = coords)

    # label the chart
    ax.set_title(f"Drug-Related Deaths in Connecticut in {year}")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")

    # add colorbar
    sm = ScalarMappable(cmap = cmap, norm = norm)
    sm.set_array([])
    plt.colorbar(sm, ax=  ax, label = "Number of Deaths")

    plt.tight_layout()
    if filename:
        plt.savefig(filename)
    plt.show()


def main():
    # create the dataframe/ remove null values
    drug_deaths_df = pd.read_csv(DRUG_FILE)
    drug_deaths_df = drug_deaths_df.fillna(0)

    # clean lat/long data
    drug_deaths_df["CleanDeathCityGeo"] = drug_deaths_df["DeathCityGeo"].str.split('\n').str[-1]
    drug_deaths_df["CleanDeathCityGeo"] = drug_deaths_df["CleanDeathCityGeo"].str.strip("()")
    drug_deaths_df[["lat", "long"]] = drug_deaths_df["CleanDeathCityGeo"].str.split(",", expand = True)
    drug_deaths_df["lat"] = drug_deaths_df["lat"].astype(float)
    drug_deaths_df["long"] = drug_deaths_df["long"].astype(float)
    drug_deaths_df = drug_deaths_df.dropna(subset = ["lat", "long"])

    # clean the date column to find the year
    drug_deaths_df["year"] = drug_deaths_df["Date"].str.split("/").str[-1]

    specific_year = int(input("What year would you like to analyze?\n"))  # Choose the year for visualization

    # filter the dataframe for deaths that occurred in the given year
    ct_df = drug_deaths_df[
        (drug_deaths_df["long"] >= MINLONG) & (drug_deaths_df["long"] <= MAXLONG) &
        (drug_deaths_df["lat"] >= MINLAT) & (drug_deaths_df["lat"] <= MAXLAT) &
        (drug_deaths_df["year"] == str(specific_year))
    ].copy()

    # apply the function to create a new column
    ct_df["grid_cell"] = ct_df.apply(assign_grid_cell, axis=1)

    # find death counts per grid cell
    deaths_per_cell = ct_df.groupby("grid_cell").size().reset_index(name = "total_deaths")

    # create a color grid
    color_grid, cmap, norm = build_color_grid(deaths_per_cell)

    # visualize the overdose deaths
    plot_death_map(color_grid, cmap, norm, specific_year, [MINLONG, MAXLONG, MINLAT, MAXLAT],
                   filename = f"{specific_year}_death_map.png")

if __name__ == "__main__":
    main()