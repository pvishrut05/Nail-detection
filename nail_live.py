"""Live nail polish using image segmentation and motion-compensated tracking.

python nail_live.py
python nail_live.py clip.mp4
python nail_live.py clip.mp4 120 --output live_test.mp4
"""
import argparse
from collections import deque
from datetime import datetime
from pathlib import Path
import time

import cv2
import numpy as np

from nail_model import NailDetector, MODEL
from nail_tracking import OpticalMotion, NailTracker, DetectorWorker
from nail_polish import paint_nails, COLORS, FINISHES


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('source', nargs='?', help='Video path; omit for webcam')
    parser.add_argument('frames', nargs='?', type=int, default=0, help='Headless frame limit')
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--width', type=int, default=960, help='Maximum processing width')
    parser.add_argument('--model', type=Path, default=MODEL)
    parser.add_argument('--confidence', type=float, default=0.45)
    parser.add_argument('--output', type=Path, help='Record to this path')
    parser.add_argument('--no-mirror', action='store_true')
    parser.add_argument('--sync', action='store_true', help='Synchronous inference for reproducible comparisons')
    args = parser.parse_args()
    if args.width < 160 or args.frames < 0 or not 0 < args.confidence < 1:
        parser.error('width must be >=160, frames >=0, and confidence between 0 and 1')
    return args


def toolbar(image, chosen, finish, fps, inference_ms, count, paused):
    h, w = image.shape[:2]
    shown = cv2.copyMakeBorder(image, 0, 92, 0, 0, cv2.BORDER_CONSTANT, value=(24,24,24))
    box = min(42, max(15, (w-24)//len(COLORS)-8))
    for i, (name, color) in enumerate(COLORS):
        x = 12+i*(box+8)
        cv2.rectangle(shown, (x,h+9), (x+box,h+42), color, -1)
        if i == chosen:
            cv2.rectangle(shown, (x-2,h+7), (x+box+2,h+44), (255,255,255), 2)
        cv2.putText(shown, str(i+1), (x+5,h+31), cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1)
    status = f'{COLORS[chosen][0]} | {FINISHES[finish][0]} | {fps:.0f} fps | {count} nails'
    if paused:
        status += ' | paused'
    cv2.putText(shown,status,(12,h+62),cv2.FONT_HERSHEY_SIMPLEX,.42,(240,240,240),1)
    cv2.putText(shown,'1-6 color  m finish  o outline  p original  space pause  r record  q quit',
                (12,h+82),cv2.FONT_HERSHEY_SIMPLEX,.36,(190,190,190),1)
    return shown, box


def make_writer(path, fps, shape):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),fps,(shape[1],shape[0]))
    if not writer.isOpened():
        raise RuntimeError(f'Could not create recording: {path}')
    return writer


def main():
    args = arguments()
    # Fail clearly before opening the camera if the model/runtime is missing.
    detector = NailDetector(args.model,args.confidence)
    cap = cv2.VideoCapture(args.source if args.source else args.camera)
    if not args.source:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT,round(args.width*.75))
        cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
    if not cap.isOpened():
        raise SystemExit('Could not open video/camera. Check the path, camera index, and camera permission.')
    input_fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(input_fps) or input_fps <= 0:
        input_fps = 30.0
    synchronous = args.sync or args.frames > 0
    worker = None if synchronous else DetectorWorker(detector)
    tracker, motion = NailTracker(), OpticalMotion()
    chosen, finish = 0, 1
    outline = original = paused = False
    writer = None
    count = 0
    times = deque(maxlen=30)
    last_wall = time.perf_counter()
    inference_ms = 0
    click = {'xy':None}
    frame = None
    try:
        if not args.frames:
            cv2.namedWindow('nail try-on',cv2.WINDOW_AUTOSIZE)
            def on_mouse(event,x,y,flags,param):
                if event == cv2.EVENT_LBUTTONDOWN:
                    click['xy'] = (x,y)
            cv2.setMouseCallback('nail try-on',on_mouse)
        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    break
                if not args.source and not args.no_mirror:
                    frame = cv2.flip(frame,1)
                if frame.shape[1] > args.width:
                    frame = cv2.resize(frame,(args.width,round(frame.shape[0]*args.width/frame.shape[1])))
                count += 1
                wall = time.perf_counter()
                # Offline validation uses video time, not the speed of the test machine.
                stamp = count/input_fps if args.frames else wall
                movement = motion.update(frame)
                tracker.advance(count,stamp,movement)
                if synchronous:
                    start = time.perf_counter()
                    detections = detector.detect_live(frame)
                    inference_ms = (time.perf_counter()-start)*1000
                    tracker.incorporate(detections,count,stamp,stamp)
                else:
                    result = worker.poll()
                    if result is not None:
                        source_id,source_time,detections,elapsed = result
                        tracker.incorporate(detections,source_id,source_time,stamp)
                        inference_ms = elapsed*1000
                    worker.submit(count,stamp,frame)
                times.append(time.perf_counter()-last_wall)
                last_wall = time.perf_counter()
            masks = tracker.masks(stamp)
            shown = frame.copy() if original else paint_nails(frame,masks,COLORS[chosen][1],FINISHES[finish][1])
            if outline:
                for mask, _ in masks:
                    contours,_ = cv2.findContours(np.uint8(mask>.5),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(shown,contours,-1,(0,255,0),1)
            fps = 1/max(1e-6,float(np.mean(times))) if times else 0
            shown, box = toolbar(shown,chosen,finish,fps,inference_ms,len(masks),paused)
            if writer is None and (args.output is not None or args.frames):
                path = args.output or Path('live_test.mp4')
                writer = make_writer(path,input_fps,shown.shape)
                print(f'Recording: {path}')
            if writer is not None and not paused:
                writer.write(shown)
            if args.frames:
                if count >= args.frames:
                    break
                continue
            cv2.imshow('nail try-on',shown)
            key = cv2.waitKey(15 if paused else 1) & 0xFF
            if click['xy'] is not None:
                x,y = click['xy']
                for i in range(len(COLORS)):
                    if 12+i*(box+8) <= x <= 12+i*(box+8)+box and frame.shape[0]+9 <= y <= frame.shape[0]+42:
                        chosen = i
                click['xy'] = None
            if key == ord('q'):
                break
            if ord('1') <= key <= ord('6'):
                chosen = key-ord('1')
            elif key == ord('m'):
                finish = (finish+1)%len(FINISHES)
            elif key == ord('o'):
                outline = not outline
            elif key == ord('p'):
                original = not original
            elif key == ord(' '):
                paused = not paused
                if not paused:
                    # Pause is not evidence that an unseen nail persisted for minutes.
                    tracker.reset(min_source_id=count+1)
                    motion.previous = None
            elif key == ord('r'):
                if writer is not None:
                    writer.release()
                    writer = None
                    args.output = None
                    print('Recording stopped')
                else:
                    path = Path('recordings')/datetime.now().strftime('nails_%Y%m%d_%H%M%S.mp4')
                    writer = make_writer(path,input_fps,shown.shape)
                    print(f'Recording: {path}')
    finally:
        if worker is not None:
            worker.close()
        if writer is not None:
            writer.release()
        cap.release()
        cv2.destroyAllWindows()
    print(f'{count} frames processed; last inference {inference_ms:.0f} ms')


if __name__ == '__main__':
    main()
