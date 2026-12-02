'''Script containing the transformations required in order to extract Precipitation TS for the 3 examined basins from the CLIMADAT-GRid dataset, as lumped average values'''
#===LIBRARIES===
import os
import numpy as np
import pandas as pd
import geopandas as gpd #for shp
import xarray as xr #for netCDF
import rioxarray as rio #for transformation into .tif
import pyproj as pyr #for projection/reprojection


#Import basin shapefiles
Geometry_Path = r'C:\Υπολογιστής\ΕΜΠ\Διπλωματική Εργασία\Δεδομένα\Γεωχωρικά Δεδομένα\All_Basins_shp' #Path used to store geospatial data
B_Kifisos = gpd.read_file(os.path.join(Geometry_Path, 'BK_Polygon.shp')).to_crs(epsg=4326)
Evinos = gpd.read_file(os.path.join(Geometry_Path, 'Evinos_Polygon.shp')).to_crs(epsg=4326)
Mornos = gpd.read_file(os.path.join(Geometry_Path, 'Mornos_Polygon.shp')).to_crs(epsg=4326)
print(B_Kifisos)

def CLIMADATGRid_Precipitation_TS(Geometries,Year_Range,Data_Path,Export_Path,Test_Path):
    #Import CLIMADATGRid
    Pr = []
    Geo_Name = ""
    #Precipitation (mm) = 'pr', Time (Days) = "time", Latitude = "lat", Longtitude = "lon"
    for year in Year_Range: #Load all .nc
        ds_year = xr.open_dataset(Data_Path.format(year),chunks={'time':1, 'lat':256, 'lon':256})
        p_year = ds_year['pr']
        #Coordinate transformation from lon,lan to WGS84
        if not p_year.rio.crs:
            p_year = p_year.rio.write_crs("EPSG:4326")
        
        Pr.append(p_year)
    Pr = xr.concat(Pr, dim='time')
    print(Pr)
    #Reprojection check
    testPr = Pr.isel(time=0)
    testPr.rio.write_crs("EPSG:4326", inplace=True)
    TestExportPath = os.path.join(Test_Path, 'precip_test.tif')
    testPr.rio.to_raster(TestExportPath) #Save as .tif for reprojection check

    for geom in Geometries:
        Geo_Name = str(geom['name'].iloc[0])
        #Reduce region to basins
        Pr_Geo_Name = Pr.rio.clip(geom.geometry, geom.crs)
        #Clipping check
        testGeometry = Pr_Geo_Name.isel(time=0)
        testGeometry.rio.to_raster(os.path.join(Test_Path, 'precip_test_geometry.tif'))

        #Averaging for each basin
        mean_Geo_Name = Pr_Geo_Name.mean(dim=["lat", "lon"], skipna=True)
        df_Geo_Name = mean_Geo_Name.to_dataframe(name="precip_mm_day").reset_index() #Tranformation to TS object
        #export to .csv
        df_Geo_Name.to_csv(os.path.join(Export_Path, f'Pr_{Geo_Name}_timeseries.csv'), index=False)


loop_path = r'D:\CLIMADAT_GRid_1km\CLIMADATGRid_pr\CLIMADATGRid_pr_daily_{}.nc' #General path of stored .nc files
range_years = range(1981, 2019)
Geo_List = [B_Kifisos, Evinos, Mornos]
export_directory = r'C:\Υπολογιστής\ΕΜΠ\Διπλωματική Εργασία\Δεδομένα\Χρονοσειρές' #Path used to store resulting TS
test_directory = r'C:\Υπολογιστής\ΕΜΠ\Διπλωματική Εργασία\Δεδομένα\Graphs\Tests' #Path used to store tests
Res = CLIMADATGRid_Precipitation_TS(Geo_List, range_years, loop_path, export_directory,test_directory)