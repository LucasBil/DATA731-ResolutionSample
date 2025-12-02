from PointCloud import PointCloud
import argparse

# ==============================
# 1. PARAMÈTRES GLOBAUX
# ==============================

parser = argparse.ArgumentParser(description="Generate obj from polygone and esquice")
parser.add_argument("--file", required=True, type=str, help="Path of default 3D object")
parser.add_argument("--out", default="./output.ply", type=str, help="Path of generate 3D object")
parser.add_argument("--r", default=2, type=int, help="Ratio of upsample 3D object")
parser.add_argument("--heatmap", default=None, type=str, help="Path of the 3D heatmap")
parser.add_argument("--poisson", default=False, type=int, help="Use poisson effect from make a mesh")
args = parser.parse_args()

FILE = args.file
OUT = args.out
RATIO = args.r
HEATMAP = args.heatmap
POISSON = args.poisson

# ==============================
# PROGRAMS
# ==============================

print(f"Loading 3D object : {FILE}")
pointcloud = PointCloud.load(FILE)
print(f" -> Loading success (points={len(pointcloud.points)})")

if HEATMAP:
    print("Generate heatmap...")
    heatmap = pointcloud.color_by_entropy()
    heatmap.export(HEATMAP)
    print(f" -> Heatmap exported to {HEATMAP}")
    
print(f"Upsample 3D objects by {RATIO} ...")
upsample = pointcloud.gauss_upsample(RATIO)
upsample.export(OUT, POISSON)
print(f" -> Upsample exported to {OUT} (points={len(upsample.points)})")