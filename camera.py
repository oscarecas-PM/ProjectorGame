import cv2
import numpy as np
import config


class Camera:
    def __init__(self, camera_index=None):
        self.index = camera_index if camera_index is not None else config.DEFAULT_CAMERA_INDEX
        self.cap = None
        self.bg_subtractor = None
        self._learning_rate = config.MOG2_LEARNING_RATE_NORMAL
        self._boost_frames_remaining = 0
        self._suppress_until = 0  # timestamp (ms) until which detection is suppressed

        # Morphological kernels
        self._open_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (config.MORPH_OPEN_KERNEL, config.MORPH_OPEN_KERNEL))
        self._close_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (config.MORPH_CLOSE_KERNEL, config.MORPH_CLOSE_KERNEL))
        self._erode_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (config.MORPH_ERODE_KERNEL, config.MORPH_ERODE_KERNEL))

    def open(self):
        self.cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            # Fallback without DSHOW
            self.cap = cv2.VideoCapture(self.index)
        if not self.cap.isOpened():
            return False

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)

        # Try to disable auto-exposure and auto white balance
        self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # manual mode
        self.cap.set(cv2.CAP_PROP_AUTO_WB, 0)

        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=config.MOG2_HISTORY,
            varThreshold=config.MOG2_VAR_THRESHOLD,
            detectShadows=config.MOG2_DETECT_SHADOWS,
        )
        return True

    def close(self):
        if self.cap:
            self.cap.release()
            self.cap = None

    @property
    def is_open(self):
        return self.cap is not None and self.cap.isOpened()

    def read_frame(self):
        """Read a raw frame from camera. Returns frame (BGR) or None."""
        if not self.is_open:
            return None
        ret, frame = self.cap.read()
        return frame if ret else None

    def notify_scene_change(self, current_time_ms):
        """Call when scene state changes to suppress detection and boost learning."""
        self._suppress_until = current_time_ms + config.SCENE_CHANGE_SUPPRESS_MS
        self._boost_frames_remaining = config.MOG2_BOOST_FRAMES

    def detect_blobs(self, frame, current_time_ms):
        """Run background subtraction and blob detection.
        Returns list of (cx, cy, area) tuples and the annotated debug frame.
        """
        if frame is None or self.bg_subtractor is None:
            return [], frame

        # Determine learning rate
        if self._boost_frames_remaining > 0:
            lr = config.MOG2_LEARNING_RATE_BOOST
            self._boost_frames_remaining -= 1
        else:
            lr = config.MOG2_LEARNING_RATE_NORMAL

        # Apply background subtraction
        fg_mask = self.bg_subtractor.apply(frame, learningRate=lr)

        # Morphological cleanup
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self._open_kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, self._close_kernel)
        fg_mask = cv2.erode(fg_mask, self._erode_kernel)

        # Suppress detection during scene change cooldown
        if current_time_ms < self._suppress_until:
            return [], frame

        # Find contours
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        blobs = []
        debug_frame = frame.copy()
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < config.MIN_BLOB_AREA:
                continue
            M = cv2.moments(contour)
            if M["m00"] == 0:
                continue
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            blobs.append((cx, cy, area))

            # Annotate debug frame
            cv2.circle(debug_frame, (cx, cy), 15, (0, 255, 0), 3)
            cv2.drawContours(debug_frame, [contour], -1, (0, 255, 0), 2)

        return blobs, debug_frame

    @staticmethod
    def transform_points(points, homography):
        """Transform (cx, cy) points from camera space to projector space.
        points: list of (cx, cy, ...) tuples
        homography: 3x3 numpy array
        Returns list of (px, py) tuples in projector coordinates.
        """
        if not points or homography is None:
            return []

        cam_pts = np.array([[p[0], p[1]] for p in points], dtype=np.float32)
        cam_pts = cam_pts.reshape(-1, 1, 2)
        proj_pts = cv2.perspectiveTransform(cam_pts, homography)
        return [(int(p[0][0]), int(p[0][1])) for p in proj_pts]
