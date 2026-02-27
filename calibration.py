import json
import time
import cv2
import numpy as np
import pygame
import config

# Bright green marker color — easy to isolate from camera auto-exposure changes
MARKER_COLOR_PG = (0, 255, 0)  # pygame RGB
MARKER_COLOR_HSV_LOW = np.array([35, 50, 50])   # HSV lower bound
MARKER_COLOR_HSV_HIGH = np.array([85, 255, 255]) # HSV upper bound


def _detect_marker_color(frame):
    """Detect bright green marker using HSV color isolation.
    Returns (cx, cy, area) or None.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, MARKER_COLOR_HSV_LOW, MARKER_COLOR_HSV_HIGH)

    # Light cleanup — don't be too aggressive
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, mask

    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    if area < 20:
        return None, mask

    M = cv2.moments(largest)
    if M["m00"] == 0:
        return None, mask

    cx = M["m10"] / M["m00"]
    cy = M["m01"] / M["m00"]
    return (cx, cy, area), mask


def run_calibration(camera_index=None):
    """Run the calibration flow: project markers, capture, compute homography."""
    from camera import Camera

    cam = Camera(camera_index)
    if not cam.open():
        print("ERROR: Could not open camera for calibration.")
        return False

    # Initialize pygame fullscreen on projector
    pygame.init()
    config.detect_display_resolution()
    print(f"  Display resolution: {config.PROJECTOR_WIDTH}x{config.PROJECTOR_HEIGHT}")
    screen = pygame.display.set_mode(
        (config.PROJECTOR_WIDTH, config.PROJECTOR_HEIGHT),
        pygame.FULLSCREEN)
    pygame.display.set_caption("Calibration")

    W = config.PROJECTOR_WIDTH
    H = config.PROJECTOR_HEIGHT
    inset_x = int(W * config.CALIBRATION_INSET)
    inset_y = int(H * config.CALIBRATION_INSET)

    # 4 corner marker positions in projector space + 1 center for validation
    proj_points = [
        (inset_x, inset_y),                    # top-left
        (W - inset_x, inset_y),                # top-right
        (W - inset_x, H - inset_y),            # bottom-right
        (inset_x, H - inset_y),                # bottom-left
        (W // 2, H // 2),                       # center (validation)
    ]

    cam_points = []
    settle = config.CALIBRATION_SETTLE_FRAMES

    print("Starting calibration (green marker, HSV detection)...")
    print("Make sure the projector is displaying on the wall and the camera can see it.")
    print(f"  Settle frames: {settle}, marker radius: {config.CALIBRATION_MARKER_RADIUS}px")

    # Initial warmup — show black, let camera auto-expose
    screen.fill(config.COLOR_BLACK)
    pygame.display.flip()
    print("  Warming up camera (2s)...")
    for _ in range(60):
        cam.read_frame()
        pygame.time.wait(33)

    # Diagnostic: show all markers at once, save camera view
    screen.fill(config.COLOR_BLACK)
    for px, py in proj_points:
        pygame.draw.circle(screen, MARKER_COLOR_PG, (px, py), config.CALIBRATION_MARKER_RADIUS)
    # Draw corner labels
    font = pygame.font.SysFont(None, 36)
    labels = ["TL", "TR", "BR", "BL", "C"]
    for (px, py), lbl in zip(proj_points, labels):
        text = font.render(lbl, True, config.COLOR_WHITE)
        screen.blit(text, (px + config.CALIBRATION_MARKER_RADIUS + 5, py - 10))
    # Draw border rectangle to show full screen extent
    pygame.draw.rect(screen, config.COLOR_RED,
                     (0, 0, W, H), 3)
    pygame.display.flip()

    for _ in range(settle):
        cam.read_frame()
        pygame.time.wait(33)
    diag_frame = cam.read_frame()
    if diag_frame is not None:
        cv2.imwrite("debug_all_markers.png", diag_frame)
        print("  Diagnostic: saved debug_all_markers.png (all 5 markers + red border)")

    # Back to black before starting individual detection
    screen.fill(config.COLOR_BLACK)
    pygame.display.flip()
    for _ in range(settle // 2):
        cam.read_frame()
        pygame.time.wait(33)

    for i, (px, py) in enumerate(proj_points):
        label = ["top-left", "top-right", "bottom-right", "bottom-left", "center"][i]
        print(f"  Marker {i+1}/5 ({label}) at proj ({px}, {py})...")

        # Check for quit events
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                _cleanup(cam, screen)
                return False

        # Show black screen first to clear previous marker
        screen.fill(config.COLOR_BLACK)
        pygame.display.flip()
        for _ in range(settle // 2):
            cam.read_frame()
            pygame.time.wait(33)

        # Project green marker
        screen.fill(config.COLOR_BLACK)
        pygame.draw.circle(screen, MARKER_COLOR_PG,
                           (px, py), config.CALIBRATION_MARKER_RADIUS)
        pygame.display.flip()

        # Let camera settle with marker visible
        for _ in range(settle):
            cam.read_frame()
            pygame.time.wait(33)

        # Try detection over several frames, take best result
        best = None
        last_frame = None
        last_mask = None
        for attempt in range(10):
            frame = cam.read_frame()
            if frame is None:
                continue
            last_frame = frame
            result, mask = _detect_marker_color(frame)
            last_mask = mask
            if result is not None:
                cx, cy, area = result
                if best is None or area > best[2]:
                    best = result
                    cv2.imwrite(f"debug_frame_{i}.png", frame)
                    cv2.imwrite(f"debug_mask_{i}.png", mask)
            pygame.time.wait(33)

        if best is not None:
            cx, cy, area = best
            cam_points.append((cx, cy))
            print(f"    Detected at camera ({cx:.1f}, {cy:.1f}) [area={area:.0f}]")
        else:
            # Always save debug images on failure
            if last_frame is not None:
                cv2.imwrite(f"debug_frame_{i}.png", last_frame)
                hsv = cv2.cvtColor(last_frame, cv2.COLOR_BGR2HSV)
                cv2.imwrite(f"debug_hsv_{i}.png", hsv)
                if last_mask is not None:
                    cv2.imwrite(f"debug_mask_{i}.png", last_mask)
                # Also save the green channel isolated
                green_ch = last_frame[:, :, 1]  # BGR -> G channel
                cv2.imwrite(f"debug_green_{i}.png", green_ch)
            print(f"ERROR: Could not detect marker {i+1}.")
            print(f"  Debug images saved: debug_frame_{i}.png, debug_mask_{i}.png, debug_hsv_{i}.png, debug_green_{i}.png")
            _cleanup(cam, screen)
            return False

    # Compute homography from 4 corner points
    src = np.array(cam_points[:4], dtype=np.float32)
    dst = np.array(proj_points[:4], dtype=np.float32)
    H, status = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)

    if H is None:
        print("ERROR: Homography computation failed.")
        _cleanup(cam, screen)
        return False

    # Validate with 5th center point
    center_cam = np.array([[cam_points[4]]], dtype=np.float32)
    center_proj = cv2.perspectiveTransform(center_cam, H)
    reprojected = (center_proj[0][0][0], center_proj[0][0][1])
    expected = proj_points[4]
    error = np.sqrt((reprojected[0] - expected[0])**2 + (reprojected[1] - expected[1])**2)
    print(f"  Validation: reprojection error = {error:.1f}px (threshold: {config.CALIBRATION_REPROJECTION_THRESHOLD}px)")

    if error > config.CALIBRATION_REPROJECTION_THRESHOLD:
        print("WARNING: Reprojection error exceeds threshold. Calibration may be inaccurate.")
        print("  Consider re-running calibration with better conditions.")

    # Save calibration
    calib_data = {
        "homography": H.tolist(),
        "cam_points": cam_points,
        "proj_points": [list(p) for p in proj_points],
        "reprojection_error": float(error),
        "timestamp": time.time(),
    }
    with open(config.CALIBRATION_FILE, "w") as f:
        json.dump(calib_data, f, indent=2)

    print(f"Calibration saved to {config.CALIBRATION_FILE}")

    # Show success screen briefly
    screen.fill(config.COLOR_BLACK)
    font = pygame.font.SysFont(None, 48)
    text = font.render(f"Calibration complete! Error: {error:.1f}px", True, config.COLOR_GREEN)
    text_rect = text.get_rect()
    text_rect.center = (W // 2, H // 2)
    screen.blit(text, text_rect)
    pygame.display.flip()
    pygame.time.wait(2000)

    # Clean up debug images
    import glob, os
    for f in glob.glob("debug_*.png"):
        try:
            os.remove(f)
        except OSError:
            pass

    _cleanup(cam, screen)
    return True


def load_calibration():
    """Load homography from calibration file. Returns 3x3 numpy array or None."""
    try:
        with open(config.CALIBRATION_FILE, "r") as f:
            data = json.load(f)
        H = np.array(data["homography"], dtype=np.float64)
        print(f"Loaded calibration (reprojection error: {data.get('reprojection_error', '?')}px)")
        return H
    except (FileNotFoundError, json.JSONDecodeError, KeyError) as e:
        return None


def _cleanup(cam, screen):
    cam.close()
    pygame.quit()
