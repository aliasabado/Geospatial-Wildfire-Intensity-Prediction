import pandas as pd
import geopandas as gpd

wildfire_df = pd.read_csv('datasets/output/wildfire_data.csv')

wildfire_df = wildfire_df.dropna(subset=['latitude', 'longitude'])

bc_boundary = gpd.read_file("datasets/BC_Boundary_Terrestrial.gpkg/BC_Boundary_Terrestrial.gpkg", 
                            layer="BC_Boundary_Terrestrial_Multipart")

fire_points = gpd.GeoDataFrame(
    wildfire_df,
    geometry=gpd.points_from_xy(
        wildfire_df["longitude"],
        wildfire_df["latitude"]
    ),
    crs="EPSG:4326"
)
bc_boundary = bc_boundary.to_crs("EPSG:4326")
bc_shape = bc_boundary.geometry.union_all()

# Keep points inside or on BC's boundary
fires_bc = fire_points[
    fire_points.geometry.intersects(bc_shape)
].copy()

print("Wildfires in Canada:", len(wildfire_df))
print("Wildfires in BC:", len(fires_bc))

fires_bc.drop(columns="geometry").to_csv(
    "datasets/output/wildfires_bc.csv",
    index=False
)