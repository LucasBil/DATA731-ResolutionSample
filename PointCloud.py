from sklearn.neighbors import NearestNeighbors
import trimesh
from tqdm.contrib.concurrent import thread_map
import matplotlib.pyplot as plt
import numpy as np
import os
from skimage import measure
import pymeshfix

class PointCloud:
    def __init__(self, points=[], colors=[]):
        self.points = np.asarray(points)
        self.colors = np.asarray(colors)
        
    def load(path:str) -> 'PointCloud':
        def get_colors(geom, points):
            if geom.visual is None:
                return np.ones((len(points), 3))
            if hasattr(geom.visual, "vertex_colors"):
                if geom.visual.vertex_colors is not None:
                    from sklearn.neighbors import NearestNeighbors
                    nbrs = NearestNeighbors(n_neighbors=1, n_jobs=-1).fit(geom.vertices)
                    _, idx = nbrs.kneighbors(points)
                    cols = geom.visual.vertex_colors[idx.flatten()][:, :3]
                    return cols.astype(float) / 255.0
            return np.ones((len(points), 3))
                    
        pointCloud = PointCloud()
        geometries = trimesh.load(path)
        
        if isinstance(geometries, trimesh.Trimesh):
            pointCloud.points = geometries.vertices.copy()
            pointCloud.colors = get_colors(geometries, pointCloud.points)
        elif isinstance(geometries, trimesh.Scene):
            meshes = [g for g in geometries.geometry.values()]
            mesh = trimesh.util.concatenate(meshes)
            pointCloud.points = mesh.vertices.copy()
            pointCloud.colors = get_colors(geometries, pointCloud.points)
        else:
            pointCloud.points = geometries.vertices.copy()
            if geometries.colors is not None:
                pointCloud.colors = geometries.colors[:, :3] / 255.0
            else:
                pointCloud.colors = np.ones_like(pointCloud.points)
            
        return pointCloud
    
    def normalize(self) -> 'PointCloud':
        points = np.asarray(self.points)
        min_vals = points.min(axis=0)
        max_vals = points.max(axis=0)
        scale = max_vals - min_vals
        scale[scale == 0] = 1
        normalized = (points - min_vals) / scale
        return PointCloud(normalized, self.colors)
    
    def normals(self, k:int=10):
        def normal(i, points, idx):
            neighbors = points[idx[i, 1:]]
            cov = np.cov(neighbors - self.points[i], rowvar=False)
            _, eigvecs = np.linalg.eigh(cov)
            return eigvecs[:, 0]
            
        nbrs = NearestNeighbors(n_neighbors=k+1, n_jobs=-1).fit(self.points)
        _, idx = nbrs.kneighbors(self.points)
        
        normals = thread_map(
            lambda i: normal(i, self.points, idx),
            range(len(self.points)),
            max_workers=os.cpu_count()
        )
        
        return  np.vstack(normals)
    
    def color_by_entropy(self) -> 'PointCloud':
        def color_by_entropy(H):
            Hn = (H - H.min())/(H.max() - H.min() + 1e-8)
            colors = plt.cm.viridis(Hn)[:,:3] # (lower) blue -> green -> yellow (greater)
            return colors
        
        H = self.local_entropy()
        colors = color_by_entropy(H)
        return PointCloud(self.points, colors)
    
    def local_entropy(self, neighborhood:int=30, bins: int = 20) -> np.ndarray:
        def entropy_from_dist(dist_row, bins):
            hist, _ = np.histogram(dist_row, bins=bins, density=True)
            hist = hist[hist > 0]
            p = hist / np.sum(hist)
            return -np.sum(p * np.log2(p))
        
        nn = NearestNeighbors(n_neighbors=neighborhood+1, n_jobs=-1).fit(self.points)
        dists, _ = nn.kneighbors(self.points)
        dists = dists[:,1:]  # ignorer distance à soi-même
        
        H = thread_map(
            lambda i: entropy_from_dist(dists[i], bins), range(len(dists)),
            max_workers=os.cpu_count()
        )
        return np.asarray(H)
    
    def simplify(self, ratio=0.5) -> 'PointCloud':
        H = self.local_entropy()
        keep = int(len(H) * ratio)
        idx = np.argsort(-H)[:keep]
        
        points = self.points[idx]
        colors = self.colors[idx]
        return PointCloud(points, colors)
    
    def upsample(self, base_factor:int=2, neighborhood:int=5) -> 'PointCloud':
        def upsample(i, points, idx, factor=2):
            new_pts = []
            neighbors = points[idx[i, 1:]]
            for _ in range(factor):
                neighbor = neighbors[np.random.randint(len(neighbors))]
                new_point = points[i] + (neighbor - points[i]) * np.random.rand()
                new_pts.append(new_point)
            return np.array(new_pts)
        
        points = np.asarray(self.points)
        nbrs = NearestNeighbors(n_neighbors=neighborhood+1, n_jobs=-1).fit(points)
        _, idx = nbrs.kneighbors(points)
        
        H = self.local_entropy()
        factor = np.ceil(base_factor * (1 + H)).astype(int)
        
        new_points = thread_map(
            lambda i: upsample(i, points, idx, factor=factor[i]),
            range(len(points)),
            max_workers=os.cpu_count()
        )
        new_points = np.vstack(new_points)
        
        return PointCloud(np.vstack([points, new_points]))
    
    def gauss_upsample(self, base_factor:int=2, sigma_normal=0.01, sigma_jitter=0.005) -> 'PointCloud':
        def upsample(p, n, factor=2, sigma_normal=0.01, sigma_jitter=0.005):
            new_pts = []
            for _ in range(factor):
                delta_n = n * np.random.normal(0, sigma_normal)
                delta_r = np.random.normal(0, sigma_jitter, size=3)
                new_pts.append(p + delta_n + delta_r)
            return np.array(new_pts)
        
        points = np.asarray(self.points)
        normals = np.asarray(self.normals())
        H = self.local_entropy()
        factor = np.ceil(base_factor * (1 + H)).astype(int)
        
        new_points = thread_map(
            lambda i: upsample(points[i], normals[i], factor=factor[i], sigma_normal=sigma_normal, sigma_jitter=sigma_jitter),
            range(len(points)),
            max_workers=os.cpu_count()
        )
        new_points = np.vstack(new_points)
        
        return PointCloud(np.vstack([points, new_points]))
    
    def poisson_reconstruct(self, resolution=300):
        def voxel_size(target_resolution=300):
            mins = self.points.min(axis=0)
            maxs = self.points.max(axis=0)
            dims = maxs - mins
            max_dim = dims.max()

            voxel_size = max_dim / target_resolution
            return voxel_size
        
        size = voxel_size(resolution)
        min_bounds = self.points.min(axis=0)
        max_bounds = self.points.max(axis=0)
        dims = ((max_bounds - min_bounds) / size).astype(int) + 3
        
        vox = np.zeros(dims, dtype=np.uint8)
        idx = ((self.points - min_bounds) / size).astype(int)
        vox[idx[:,0], idx[:,1], idx[:,2]] = 1
        
        verts, faces, _, _ = measure.marching_cubes(vox, level=0)
        verts = verts * size + min_bounds
        
        meshfix = pymeshfix.MeshFix(verts, faces)
        meshfix.repair()
        
        mesh = trimesh.Trimesh(meshfix.v, meshfix.f)
        return mesh
    
    def show(self) -> None:
        trimesh.points.PointCloud(self.points, colors=self.colors).show()
        
    def export(self, path:str, poisson=False) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if poisson:
            normalized = self.normalize()
            object = normalized.poisson_reconstruct(poisson)
        else:
            if self.colors.shape == self.points.shape:
                object = trimesh.points.PointCloud(self.points, colors=self.colors)
            else:
                object = trimesh.points.PointCloud(self.points)
        object.export(path)