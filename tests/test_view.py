import unittest
import numpy as np
from inkdepth import DepthView


class MemorySource:
    def __init__(self, native=False):
        self.n = 0
        self.data = np.arange(9*19*23, dtype=np.uint8).reshape(9,19,23)
        self.level = np.full((3,5,6),31,dtype=np.uint8)
        self.native = native

    def meta(self, name):
        assert name == ".zattrs"
        return {"multiscales": [dict(axes=[dict(name=n) for n in "zyx"],
                datasets=[dict(path=str(k),coordinateTransformations=[dict(type="scale",scale=s)])
                          for k,s in [(0,[1,1,1]),(2,[4 if self.native else 1,4,4])]])]}

    def array(self, level):
        return dict(shape=list((self.level if level else self.data).shape), chunks=[4,7,9])

    def chunk(self, level, key):
        self.n += 1
        a=self.level if level else self.data
        iz,iy,ix=map(int,key.split("/")[1].split("."))
        return a[iz*4:iz*4+4,iy*7:iy*7+7,ix*9:ix*9+9]


def reference(a):
    return np.array([[[round(float(a[z:z+4,y:y+4,x:x+4].mean()))
                       for x in range(0,23,4)] for y in range(0,19,4)]
                       for z in range(0,9,4)],dtype=np.uint8)


class Views(unittest.TestCase):
    def test_strict_no_data(self):
        src=MemorySource()
        with self.assertRaisesRegex(ValueError,"depth conflict"):
            DepthView(src)
        self.assertEqual(src.n,0)

    def test_scattered_odd_boundaries(self):
        src=MemorySource()
        view=DepthView(src,intent="xyz",tile=3,cache_bytes=0)
        ref=reference(src.data)
        jobs=[((0,0,0),(3,5,6)),((1,2,1),(2,3,5)),((0,3,2),(2,1,2))]
        outputs=view.read_regions(jobs)
        self.assertEqual(view.misses,4)
        self.assertEqual(view.resident_bytes,0)
        for got,(start,size) in zip(outputs,jobs):
            np.testing.assert_array_equal(got,ref[tuple(slice(a,a+b) for a,b in zip(start,size))])

    def test_native_and_negative_indices(self):
        v=DepthView(MemorySource(True),tile=2)
        self.assertEqual(v.read_level,2)
        np.testing.assert_array_equal(v[:,-2:,-3:],np.full((3,2,3),31))
        self.assertEqual(v[:,2:1,:].size,0)

    def test_cache_no_alias_and_eviction(self):
        src=MemorySource()
        v=DepthView(src,intent='xyz',tile=2,cache_bytes=12)
        a=v[:,:2,:2]
        a[:]=0
        np.testing.assert_array_equal(v[:,:2,:2],reference(src.data)[:,:2,:2])
        self.assertEqual(v.hits,1)
        v[:,:2,2:4]
        v[:,:2,:2]
        self.assertEqual(v.misses,3)
        self.assertLessEqual(v.resident_bytes,12)

    def test_invalid_inputs_before_reads(self):
        src=MemorySource()
        v=DepthView(src,intent="xyz")
        with self.assertRaises(ValueError):v.read_regions([((0,0,0),(4,1,1))])
        with self.assertRaises(TypeError):v[:,:,::2]
        with self.assertRaises(ValueError):v.read_regions([((0,0,0),(1,1,1))],out=[])
        with self.assertRaises(ValueError):v.read_regions([((0,0,0),(1,1,1))],out=[np.ones((1,1,1))])
        self.assertEqual(src.n,0)

    def test_xy_full_depth(self):
        src=MemorySource()
        v=DepthView(src,intent="xy")
        self.assertEqual(v.shape,(9,5,6))
        np.testing.assert_array_equal(v[:,:1,:1].ravel(),np.rint(src.data[:,:4,:4].mean((1,2))))

    def test_overlapping_outputs_follow_region_order(self):
        src = MemorySource()
        view = DepthView(src, intent="xyz", tile=2)
        dst = np.empty((1, 1, 1), np.uint8)
        regions = [((0, 0, x), dst.shape) for x in (0, 2, 1)]
        view.read_regions(regions, out=[dst, dst, dst])
        self.assertEqual(dst.item(), reference(src.data)[0, 0, 1])

    def test_distant_points_do_not_require_one_oversized_window(self):
        src = MemorySource()
        src.data = np.broadcast_to(np.uint8(7), (33, 2048, 2048))
        src.level = np.broadcast_to(np.uint8(7), (1, 512, 512))
        view = DepthView(src, intent="xy", tile=512)
        points = [((0, y, y), (1, 1, 1)) for y in (0, 511)]
        self.assertEqual([a.item() for a in view.read_regions(points)], [7, 7])
