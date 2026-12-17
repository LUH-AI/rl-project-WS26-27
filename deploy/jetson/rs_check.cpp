// Check RealSense streams and depth calibration, used by test/hardware/test_jetson.py
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <librealsense2/rs.hpp>

const int WIDTH = 848, HEIGHT = 480, FPS = 30, NUM_FRAMES = 90;

int main() {
    try {
        // --- Color and depth stream ---
        rs2::pipeline pipe;
        rs2::config config;
        config.enable_stream(RS2_STREAM_DEPTH, WIDTH, HEIGHT, RS2_FORMAT_Z16, FPS);
        config.enable_stream(RS2_STREAM_COLOR, WIDTH, HEIGHT, RS2_FORMAT_BGR8, FPS);
        rs2::device device = pipe.start(config).get_device();
        for (int i = 0; i < FPS; i++) pipe.wait_for_frames();  // warm up

        rs2::frameset frames = pipe.wait_for_frames();
        unsigned long long first = frames.get_depth_frame().get_frame_number();
        auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < NUM_FRAMES; i++) frames = pipe.wait_for_frames();
        std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
        rs2::depth_frame depth = frames.get_depth_frame();
        long long dropped = (long long)(depth.get_frame_number() - first) - NUM_FRAMES;

        const uint16_t* z = (const uint16_t*)depth.get_data();
        const uint8_t* color = (const uint8_t*)frames.get_color_frame().get_data();
        double valid = 0, brightness = 0;
        for (int i = 0; i < WIDTH * HEIGHT; i++) valid += z[i] > 0;
        for (int i = 0; i < 3 * WIDTH * HEIGHT; i++) brightness += color[i];
        pipe.stop();

        // --- Calibration health ---
        rs2::config calib_config;
        calib_config.enable_stream(RS2_STREAM_DEPTH, 256, 144, RS2_FORMAT_Z16, 90);
        rs2::pipeline_profile profile = pipe.start(calib_config);
        for (int i = 0; i < 60; i++) pipe.wait_for_frames();
        auto calib = profile.get_device().as<rs2::auto_calibrated_device>();
        auto table = calib.get_calibration_table();
        char health_json[32] = "null";
        try {
            float health = 0;
            calib.run_on_chip_calibration("{\"calib type\":0,\"speed\":3}", &health, 15000);
            snprintf(health_json, sizeof(health_json), "%.3f", health);
        } catch (const rs2::error& e) {
            fprintf(stderr, "Health check failed: %s\n", e.what());
        }
        bool unchanged = table == calib.get_calibration_table();
        pipe.stop();

        printf("{\"usb\": \"%s\", \"fps\": %.2f, \"dropped\": %lld, \"depth_valid\": %.3f, "
               "\"color_mean\": %.1f, \"health\": %s, \"table_unchanged\": %s}\n",
               device.get_info(RS2_CAMERA_INFO_USB_TYPE_DESCRIPTOR), NUM_FRAMES / elapsed.count(),
               dropped, valid / (WIDTH * HEIGHT), brightness / (3 * WIDTH * HEIGHT), health_json,
               unchanged ? "true" : "false");
    } catch (const rs2::error& e) {
        fprintf(stderr, "RealSense error: %s\n", e.what());
        return 1;
    }
    return 0;
}
