import sys
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from nail_model import Detection, NailDetector, refine_probability
from nail_tracking import Motion, NailTracker, OpticalMotion, DetectorWorker
from nail_polish import paint_nails
from evaluate_learned import scores


def mask(shape=(160,240)):
    m=np.zeros(shape,np.float32)
    cv2.rectangle(m,(80,50),(110,105),1,-1)
    return m


def translation(dx,dy,shape=(160,240)):
    x,y=np.meshgrid(np.arange(shape[1],dtype=np.float32),np.arange(shape[0],dtype=np.float32))
    return Motion(x-dx,y-dy,np.ones(shape,np.float32))


def iou(a,b):
    a,b=a>.5,b>.5
    return np.count_nonzero(a&b)/max(1,np.count_nonzero(a|b))


class TrackingTests(unittest.TestCase):
    def test_subpixel_motion_does_not_repeatedly_blur_mask(self):
        tracker=NailTracker()
        original=np.zeros((160,240),np.float32)
        cv2.ellipse(original,(95,77),(5,20),0,0,360,1,-1)
        tracker.incorporate([Detection(original,.9)],0,0,0)
        naive=original.copy()
        flow=translation(.25,0)
        for i in range(1,33):
            tracker.advance(i,i*.02,flow)
            naive=flow.warp(naive)
        expected=translation(8,0).warp(original)
        actual=tracker.masks(.64)[0][0]
        self.assertLess(np.abs(actual-expected).mean(),np.abs(naive-expected).mean()*.1)

    def test_duplicate_detection_does_not_create_extra_track(self):
        tracker=NailTracker()
        tracker.incorporate([Detection(mask(),.9),Detection(mask(),.8)],1,0,0)
        self.assertEqual(len(tracker.tracks),1)

    def test_focused_refinement_cannot_start_a_track(self):
        tracker=NailTracker()
        tracker.incorporate([Detection(mask(),.95,False)],1,0,0)
        self.assertEqual(len(tracker.tracks),0)

    def test_weak_detection_can_refresh_existing_nail(self):
        tracker=NailTracker()
        tracker.incorporate([Detection(mask(),.9)],1,0,0)
        tracker.advance(2,.4,translation(0,0))
        tracker.incorporate([Detection(mask(),.3)],2,.4,.4)
        tracker.advance(3,.7,translation(0,0))
        self.assertEqual(len(tracker.masks(.7)),1)
        self.assertAlmostEqual(tracker.tracks[0].last_seen,.4)

    def test_weak_detection_cannot_create_new_paint(self):
        tracker=NailTracker()
        tracker.incorporate([Detection(mask(),.3)],1,0,0)
        self.assertEqual(tracker.masks(0),[])

    def test_flow_support_bridges_longer_but_never_forever(self):
        tracker=NailTracker()
        tracker.incorporate([Detection(mask(),.9)],1,0,0)
        tracker.advance(2,.65,translation(0,0))
        self.assertEqual(len(tracker.masks(.65)),1)
        tracker.advance(3,1,translation(0,0))
        self.assertEqual(tracker.masks(1),[])

    def test_weak_wrong_location_does_not_refresh(self):
        tracker=NailTracker()
        tracker.incorporate([Detection(mask(),.9)],1,0,0)
        tracker.incorporate([Detection(translation(80,0).warp(mask()),.3)],2,.4,.4)
        self.assertEqual(len(tracker.tracks),1)
        self.assertEqual(tracker.tracks[0].last_seen,0)

    def test_aligned_boundary_jitter_is_damped(self):
        tracker=NailTracker()
        tracker.incorporate([Detection(mask(),.9)],1,0,0)
        tracker.incorporate([Detection(translation(2,0).warp(mask()),.9)],2,.04,.04)
        self.assertGreater(iou(tracker.tracks[0].mask,mask()),.98)

    def test_result_from_before_pause_is_rejected(self):
        tracker=NailTracker()
        tracker.reset(min_source_id=8)
        tracker.incorporate([Detection(mask(),.9)],7,0,.01)
        self.assertEqual(tracker.masks(.01),[])

    def test_brief_miss_moves_mask_instead_of_freezing(self):
        tracker=NailTracker()
        tracker.advance(1,0,None)
        tracker.incorporate([Detection(mask(),.9)],1,0,0)
        flow=translation(13,-7)
        tracker.advance(2,.033,flow)
        self.assertGreater(iou(tracker.masks(.033)[0][0],flow.warp(mask())),.99)
        self.assertEqual(len(tracker.masks(.1)),1)

    def test_expiry_clears_mask(self):
        tracker=NailTracker()
        tracker.incorporate([Detection(mask(),.9)],1,0,0)
        tracker.advance(2,.6,None)
        self.assertEqual(tracker.masks(.6),[])

    def test_async_result_is_aligned_to_current_frame(self):
        tracker=NailTracker()
        tracker.advance(1,0,None)
        tracker.advance(2,.033,translation(7,0))
        tracker.advance(3,.066,translation(7,0))
        tracker.incorporate([Detection(mask(),.9)],1,0,.066)
        expected=translation(14,0).warp(mask())
        self.assertGreater(iou(tracker.masks(.066)[0][0],expected),.99)

    def test_old_result_not_applied_without_flow_history(self):
        tracker=NailTracker()
        for i in range(40):
            tracker.advance(i,i*.01,translation(1,0))
        tracker.incorporate([Detection(mask(),.9)],0,0,.4)
        self.assertEqual(tracker.masks(.4),[])

    def test_detection_updates_same_instance(self):
        tracker=NailTracker()
        tracker.incorporate([Detection(mask(),.9)],1,0,0)
        tracker.advance(2,.033,translation(5,0))
        tracker.incorporate([Detection(translation(5,0).warp(mask()),.9)],2,.033,.033)
        self.assertEqual(list(tracker.tracks),[0])

    def test_unreliable_motion_drops_track(self):
        tracker=NailTracker()
        tracker.incorporate([Detection(mask(),.9)],1,0,0)
        flow=translation(0,0)
        flow.reliable[:]=0
        tracker.advance(2,.01,flow)
        tracker.advance(3,.15,flow)
        self.assertEqual(tracker.masks(.15),[])

    def test_large_rotation_and_zoom_warp(self):
        m=mask()
        transform=cv2.getRotationMatrix2D((95,77),35,1.3)
        inverse=cv2.invertAffineTransform(transform).astype(np.float32)
        x,y=np.meshgrid(np.arange(240,dtype=np.float32),np.arange(160,dtype=np.float32))
        motion=Motion(inverse[0,0]*x+inverse[0,1]*y+inverse[0,2],
                      inverse[1,0]*x+inverse[1,1]*y+inverse[1,2],np.ones_like(m))
        self.assertGreater(iou(motion.warp(m),cv2.warpAffine(m,transform,(240,160))),.98)

    def test_real_optical_flow_translation(self):
        rng=np.random.default_rng(7)
        frame=rng.integers(40,200,(160,240,3),dtype=np.uint8)
        frame=cv2.GaussianBlur(frame,(5,5),0)
        moved=cv2.warpAffine(frame,np.float32([[1,0,8],[0,1,4]]),(240,160))
        optical=OpticalMotion()
        self.assertIsNone(optical.update(frame))
        flow=optical.update(moved)
        self.assertGreater(iou(flow.warp(mask()),translation(8,4).warp(mask())),.85)


class RenderingTests(unittest.TestCase):
    def test_duplicate_masks_do_not_apply_polish_twice(self):
        image=np.full((160,240,3),150,np.uint8)
        m=mask()
        one=paint_nails(image,[(m,1)],(46,32,196))
        two=paint_nails(image,[(m,1),(m,1)],(46,32,196))
        np.testing.assert_array_equal(one,two)

    def test_zero_coverage_preserves_original(self):
        image=np.full((160,240,3),150,np.uint8)
        np.testing.assert_array_equal(image,paint_nails(image,[(mask(),1)],(46,32,196),opacity=0))

    def test_gloss_preserves_real_reflections(self):
        image=np.full((160,240,3),130,np.uint8)
        image[55:65,84:107]=240
        matte=paint_nails(image,[(mask(),1)],(46,32,196),gain=.6)
        gloss=paint_nails(image,[(mask(),1)],(46,32,196),gain=1.45)
        self.assertGreater(gloss[58:62,88:103].mean(),matte[58:62,88:103].mean()+10)

    def test_surrounding_skin_does_not_change_nail_shading(self):
        m=mask()
        a=np.full((160,240,3),20,np.uint8)
        b=np.full((160,240,3),240,np.uint8)
        a[m>0]=b[m>0]=150
        ra=paint_nails(a,[(m,1)],(46,32,196))
        rb=paint_nails(b,[(m,1)],(46,32,196))
        np.testing.assert_array_equal(ra[m>0],rb[m>0])

    def test_no_color_outside_mask(self):
        image=np.full((160,240,3),150,np.uint8)
        m=mask()
        painted=paint_nails(image,[(m,1)],(46,32,196))
        np.testing.assert_array_equal(image[m==0],painted[m==0])
        self.assertGreater(np.abs(painted[m==1].astype(float)-image[m==1]).mean(),10)

    def test_empty_mask_is_identity(self):
        image=np.full((160,240,3),150,np.uint8)
        np.testing.assert_array_equal(image,paint_nails(image,[],(46,32,196)))

    def test_per_nail_shading_independent_of_other_nails(self):
        image=np.full((160,240,3),140,np.uint8)
        first=mask()
        second=translation(90,0).warp(first)
        image[second>0]=210
        a=paint_nails(image,[(first,1)],(46,32,196))
        b=paint_nails(image,[(first,1),(second,1)],(46,32,196))
        np.testing.assert_array_equal(a[first>0],b[first>0])


class WorkerTests(unittest.TestCase):
    def test_worker_propagates_error_and_closes(self):
        class Broken:
            def detect(self,frame):
                raise ValueError('test error')
        worker=DetectorWorker(Broken())
        try:
            worker.submit(1,0,np.zeros((16,16,3),np.uint8))
            deadline=time.monotonic()+2
            while time.monotonic()<deadline:
                try:
                    worker.poll()
                except RuntimeError:
                    break
                time.sleep(.01)
            else:
                self.fail('worker error was not propagated')
        finally:
            worker.close()
        self.assertFalse(worker.thread.is_alive())


class GeometryTests(unittest.TestCase):
    def test_focus_only_used_when_nails_need_more_resolution(self):
        detector=NailDetector.__new__(NailDetector)
        detector.size=640
        detector.confidence=.45
        small=np.zeros((640,640),np.float32)
        small[200:220,200:220]=1
        detector.update_focus([Detection(small,.9)],(640,640,3))
        self.assertIsNotNone(detector.focus_box)
        large=np.zeros_like(small);large[100:300,100:300]=1
        detector.update_focus([Detection(large,.9)],(640,640,3))
        self.assertIsNone(detector.focus_box)

    def test_boundary_refinement_preserves_confident_interior(self):
        m=mask()
        image=np.full((160,240,3),160,np.uint8)
        image[m>0]=80
        refined=refine_probability(image,m)
        self.assertGreater(iou(refined,m),.97)
        self.assertEqual(float(refined[75,95]),1)
        self.assertEqual(float(refined[0,0]),0)
    def test_rotated_padded_views_return_original_coordinates(self):
        detector=NailDetector.__new__(NailDetector)
        image=np.zeros((160,240,3),np.uint8)
        image[50:106,80:111]=255
        detector._detect=lambda frame: [Detection((frame[:,:,0]>127).astype(np.float32),.9)]
        for view in range(4):
            result=detector.detect(image,view=view)
            np.testing.assert_array_equal(result[0].mask,mask())

    def test_empty_prediction_counts_as_failure(self):
        truth=mask()>.5
        self.assertEqual(scores(truth,np.zeros_like(truth)),(0,0,0))

    def test_empty_scene_without_false_positive_is_correct(self):
        empty=np.zeros((20,20),bool)
        self.assertEqual(scores(empty,empty),(1,1,1))


if __name__=='__main__':
    unittest.main()
