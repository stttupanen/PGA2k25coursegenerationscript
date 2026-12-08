Steps to create course file with python script from locally stored Lidar and OSM data:



1\. Define course in OpenStreetMap.org

2\. Create folder for your course like MyCourse

2\. Create subfolder input\_laz

3\. Place following files into MyCourse folder

&#x20;  lidar\_viewer.py

&#x20;  merge\_laz.py

&#x20;  osm2tgc.py

&#x20;  tgc\_definitions.py

&#x20;  tgc\_tree\_selector With names.html

4\. Create empty and flat course file like Boreal25.course with PGA2k25 Tour and place it to MyCourse folder

5\. Load lidar for your course and place them to input\_laz folder

6\. Export OSM data for your course from OpenStreetMap and place map.osm file to MyCourse folder

7\. Open PowerShell from MyCourse folder

8\. Execute python merge\_laz.py (see python requirements from python.txt)

8\. Create your course by executing python osm2tgc.py --osm map.osm --lidar merged.laz --template Boreal25.course --definitions tgc\_definitions.py --name "My Golf" --preview preview.png --out MyGolf.course --export-3d MyGolf\_3D

10\. Load generated course MyGolf.course file to PGA2k25 Tour and fine tune your course



Tree selection in tgc\_definitions.py file is possible to modify with tgc\_tree\_selector With names.html

