import os
import pygame
import config
from scene import Scene
from renderer import draw_scene, draw_camera_feed
from camera import Camera
from calibration import load_calibration
from interaction import InteractionManager


def run(mode="dev", camera_index=None):
    pygame.init()
    config.detect_display_resolution()
    print(f"Display resolution: {config.PROJECTOR_WIDTH}x{config.PROJECTOR_HEIGHT}")

    # Load scene
    scene_path = os.path.join("scene_data", "light_switch.json")
    scene = Scene.load(scene_path)

    # Setup display
    if mode == "projector":
        screen = pygame.display.set_mode(
            (config.PROJECTOR_WIDTH, config.PROJECTOR_HEIGHT),
            pygame.FULLSCREEN)
        scene_scale = 1.0
        scene_offset = (0, 0)
    else:
        screen = pygame.display.set_mode(
            (config.DEV_WINDOW_WIDTH, config.DEV_WINDOW_HEIGHT))
        scene_scale = config.DEV_SCENE_WIDTH / config.PROJECTOR_WIDTH
        scene_offset = (0, 0)

    pygame.display.set_caption("Projector Game")
    clock = pygame.time.Clock()
    interaction = InteractionManager()
    fullscreen = (mode == "projector")

    # Camera setup
    cam = Camera(camera_index)
    camera_available = False
    if mode == "projector":
        camera_available = cam.open()
        if not camera_available:
            print("WARNING: Camera not available. Projector mode requires camera.")
    else:
        # In dev mode, try to open camera but it's optional
        camera_available = cam.open()
        if not camera_available:
            print("INFO: Camera not available. Using mouse-only mode.")

    # Load calibration
    homography = load_calibration()
    if homography is not None:
        print("Calibration loaded.")
    elif mode == "projector":
        print("WARNING: No calibration found. Run --calibrate first.")

    running = True
    debug_frame = None

    while running:
        current_time = pygame.time.get_ticks()

        # Event handling
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_F11:
                    fullscreen = not fullscreen
                    if fullscreen:
                        screen = pygame.display.set_mode(
                            (config.PROJECTOR_WIDTH, config.PROJECTOR_HEIGHT),
                            pygame.FULLSCREEN)
                        scene_scale = 1.0
                        scene_offset = (0, 0)
                    else:
                        screen = pygame.display.set_mode(
                            (config.DEV_WINDOW_WIDTH, config.DEV_WINDOW_HEIGHT))
                        scene_scale = config.DEV_SCENE_WIDTH / config.PROJECTOR_WIDTH
                        scene_offset = (0, 0)

            elif event.type == pygame.MOUSEBUTTONDOWN and mode == "dev":
                hit = interaction.hit_test_mouse(
                    event.pos, scene, scene_scale, scene_offset, current_time)
                if hit:
                    changed = scene.activate_element(hit)
                    if changed:
                        interaction.mark_triggered(hit, current_time)
                        if camera_available:
                            cam.notify_scene_change(current_time)

        # Camera capture and blob detection
        proj_points = []
        if camera_available:
            frame = cam.read_frame()
            if frame is not None:
                blobs, debug_frame = cam.detect_blobs(frame, current_time)

                # Transform blobs to projector space if calibrated
                if blobs and homography is not None:
                    proj_points = Camera.transform_points(blobs, homography)

        # Camera-based hit testing (both modes)
        if proj_points:
            hits = interaction.hit_test(proj_points, scene, current_time)
            for element_name in hits:
                changed = scene.activate_element(element_name)
                if changed:
                    interaction.mark_triggered(element_name, current_time)
                    if camera_available:
                        cam.notify_scene_change(current_time)

        # Render
        screen.fill(config.COLOR_BLACK)

        if fullscreen:
            # Projector mode: scene fills screen
            draw_scene(screen, scene, scale=1.0, offset=(0, 0), show_regions=False)
        else:
            # Dev mode: scene on left, camera on right
            draw_scene(screen, scene, scale=scene_scale, offset=scene_offset,
                       show_regions=True)

            # Draw camera feed on right panel
            cam_offset = (config.DEV_SCENE_WIDTH, 0)
            cam_size = (config.DEV_CAMERA_WIDTH, config.DEV_CAMERA_HEIGHT)
            draw_camera_feed(screen, debug_frame, cam_offset, cam_size)

            # Draw blob markers on scene panel (if calibrated)
            if proj_points:
                for px, py in proj_points:
                    sx = int(px * scene_scale) + scene_offset[0]
                    sy = int(py * scene_scale) + scene_offset[1]
                    pygame.draw.circle(screen, config.COLOR_RED, (sx, sy), 8, 2)

        pygame.display.flip()
        clock.tick(config.FPS)

    cam.close()
    pygame.quit()
