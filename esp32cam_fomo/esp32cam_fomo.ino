// AI-Thinker ESP32-CAM FOMO Face Detector (Fast INT8 TFLM + Minimal Live Feed)
//
// Arduino IDE Settings:
//   - Board:            AI Thinker ESP32-CAM
//   - Partition Scheme: Huge APP (3MB No OTA/1MB SPIFFS)
//   - Upload Speed:     115200
//   - Serial Monitor:   115200 baud
//   - Library Manager:  Install "Chirale_TensorFlowLite"
//   - Wi-Fi:            2.4 GHz ONLY (ESP32 does not support 5 GHz)
//
// Live Viewer:
//   - Open http://<ESP32-IP>/ in your browser.
//   - Single HTTP request per frame (/frame.jpg with X-Face header):
//     zero JSON polling, zero slider/grid/canvas overhead.

#include "esp_camera.h"
#include "esp_heap_caps.h"
#include "img_converters.h"
#include <Arduino.h>
#include <WebServer.h>
#include <WiFi.h>

// Must stay BEFORE the tensorflow/lite/* headers so Arduino adds the library
// path
#include <Chirale_TensorFlowLite.h>

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model_data.h"

// --- Wi-Fi Config (2.4 GHz only) ---
// Leave as placeholder to run in Serial-only mode.
const char *WIFI_SSID = "PESU-EC-Campus";
const char *WIFI_PASS = "PESU-EC-Campus";

// --- AI-Thinker ESP32-CAM Camera Pins ---
#define PWDN_GPIO_NUM 32
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM 0
#define SIOD_GPIO_NUM 26
#define SIOC_GPIO_NUM 27
#define Y9_GPIO_NUM 35
#define Y8_GPIO_NUM 34
#define Y7_GPIO_NUM 39
#define Y6_GPIO_NUM 36
#define Y5_GPIO_NUM 21
#define Y4_GPIO_NUM 19
#define Y3_GPIO_NUM 18
#define Y2_GPIO_NUM 5
#define VSYNC_GPIO_NUM 25
#define HREF_GPIO_NUM 23
#define PCLK_GPIO_NUM 22

// --- Model & Inference Config ---
constexpr int kImgSize = 96;
constexpr int kGridSize = 12;
constexpr float kDetectThreshold = 0.50f;
constexpr int kJpegQuality = 55;                // Smaller = faster Wi-Fi transfer
constexpr size_t kTensorArenaSize = 512 * 1024; // Allocated in 4 MB PSRAM
constexpr uint32_t kSerialIntervalMs = 1000;    // Throttle Serial prints to avoid blocking

namespace {
const tflite::Model *tfl_model = nullptr;
tflite::MicroInterpreter *interpreter = nullptr;
TfLiteTensor *input_tensor = nullptr;
TfLiteTensor *output_tensor = nullptr;
uint8_t *tensor_arena = nullptr;
bool use_fast_quant = false; // True when input scale=1/255 and zero_point=-128

// Exact 96x96 frame passed into the model, stored as BGR for fmt2jpg(PIXFORMAT_RGB888)
uint8_t bgr_96[kImgSize * kImgSize * 3] = {};
bool has_frame = false;

// Latest detection result (sent in X-Face header of /frame.jpg)
bool last_detected = false;
bool prev_serial_detected = false;
uint32_t last_serial_ms = 0;

WebServer server(80);
bool web_ready = false;
} // namespace

// --- Minimal Live Feed Page (stored in Flash, ~950 bytes) ---
const char kIndexHtml[] PROGMEM = R"rawliteral(<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ESP32-CAM Face</title>
<style>
  body{margin:0;height:100vh;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:12px;background:#111;color:#eee;font-family:system-ui,sans-serif}
  img{width:min(90vw,320px);height:min(90vw,320px);background:#000;image-rendering:pixelated}
  #r{font-size:20px;font-weight:700;padding:6px 18px;border-radius:8px;background:#222;color:#999}
  #r.hit{background:#123c2d;color:#34d399}
</style>
</head>
<body>
<img id="v" alt="">
<div id="r">...</div>
<script>
const v=document.getElementById('v'),r=document.getElementById('r');
let prevUrl='';
async function loop(){
  try{
    const res=await fetch('/frame.jpg?t='+Date.now(),{cache:'no-store'});
    if(res.ok){
      const hit=res.headers.get('X-Face')==='1';
      r.textContent=hit?'FACE DETECTED':'NO FACE';
      r.className=hit?'hit':'';
      const url=URL.createObjectURL(await res.blob());
      v.src=url;
      if(prevUrl)URL.revokeObjectURL(prevUrl);
      prevUrl=url;
    }
  }catch(e){}
  setTimeout(loop,0);
}
loop();
</script>
</body>
</html>
)rawliteral";

// --- HTTP Handlers ---
void handleRoot() {
  server.sendHeader("Cache-Control", "no-store");
  server.send_P(200, "text/html", kIndexHtml);
}

void handleFrameJpg() {
  if (!has_frame) {
    server.send(503, "text/plain", "no frame");
    return;
  }
  uint8_t *jpg_buf = nullptr;
  size_t jpg_len = 0;
  if (!fmt2jpg(bgr_96, sizeof(bgr_96), kImgSize, kImgSize, PIXFORMAT_RGB888,
               kJpegQuality, &jpg_buf, &jpg_len) ||
      jpg_buf == nullptr) {
    server.send(500, "text/plain", "jpg err");
    return;
  }
  server.sendHeader("Cache-Control", "no-store");
  server.sendHeader("X-Face", last_detected ? "1" : "0");
  server.send_P(200, "image/jpeg", reinterpret_cast<const char *>(jpg_buf),
                jpg_len);
  free(jpg_buf);
}

bool initWiFiAndServer() {
  if (strcmp(WIFI_SSID, "YOUR_2_4GHZ_WIFI_SSID") == 0 ||
      strlen(WIFI_SSID) == 0) {
    Serial.println("Wi-Fi placeholder detected -> Serial-only mode.");
    return false;
  }

  WiFi.mode(WIFI_STA);
  WiFi.disconnect(true);
  delay(100);
  WiFi.setSleep(false);
  WiFi.setTxPower(WIFI_POWER_11dBm);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  Serial.printf("Connecting to Wi-Fi \"%s\"", WIFI_SSID);

  const uint32_t start = millis();
  while (WiFi.status() != WL_CONNECTED && (millis() - start) < 25000) {
    delay(500);
    Serial.print('.');
  }
  Serial.println();

  if (WiFi.status() != WL_CONNECTED) {
    Serial.printf("WARN: Wi-Fi failed (status=%d). Continuing Serial-only.\n",
                  static_cast<int>(WiFi.status()));
    return false;
  }

  server.on("/", HTTP_GET, handleRoot);
  server.on("/frame.jpg", HTTP_GET, handleFrameJpg);
  server.begin();

  Serial.print("Live Viewer ready -> http://");
  Serial.print(WiFi.localIP());
  Serial.println("/");
  return true;
}

bool initCamera() {
  camera_config_t config = {};
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;

  // Native 96x96 RGB565 (18 KB vs 153 KB QVGA) skips software crop/downsample
  config.pixel_format = PIXFORMAT_RGB565;
  config.frame_size = FRAMESIZE_96X96;
  config.fb_count = 2;
  config.fb_location = CAMERA_FB_IN_PSRAM;
  config.grab_mode = CAMERA_GRAB_LATEST;

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("ERROR: esp_camera_init failed (0x%x)\n", err);
    return false;
  }

  sensor_t *s = esp_camera_sensor_get();
  if (s != nullptr) {
    s->set_hmirror(s, 0);
    s->set_vflip(s, 0);
    s->set_contrast(s, 0);
    s->set_brightness(s, 0);
    s->set_exposure_ctrl(s, 1);
    s->set_gain_ctrl(s, 1);
  }
  return true;
}

bool initTFLM() {
  if (!psramFound()) {
    Serial.println("ERROR: PSRAM not detected!");
    return false;
  }

  tensor_arena = static_cast<uint8_t *>(heap_caps_aligned_alloc(
      16, kTensorArenaSize, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
  if (tensor_arena == nullptr) {
    Serial.println("ERROR: Failed to allocate tensor arena in PSRAM.");
    return false;
  }

  tfl_model = tflite::GetModel(fomo_face_int8_tflite);
  if (tfl_model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.printf("ERROR: Schema mismatch (model=%d, runtime=%d)\n",
                  tfl_model->version(), TFLITE_SCHEMA_VERSION);
    return false;
  }

  static tflite::MicroMutableOpResolver<4> resolver;
  if (resolver.AddAdd() != kTfLiteOk || resolver.AddConv2D() != kTfLiteOk ||
      resolver.AddDepthwiseConv2D() != kTfLiteOk ||
      resolver.AddSoftmax() != kTfLiteOk) {
    Serial.println("ERROR: Op resolver registration failed.");
    return false;
  }

  static tflite::MicroInterpreter static_interpreter(
      tfl_model, resolver, tensor_arena, kTensorArenaSize);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("ERROR: AllocateTensors() failed.");
    return false;
  }

  input_tensor = interpreter->input(0);
  output_tensor = interpreter->output(0);

  // Fast integer path when input is [0,1] quantized to int8 (scale=1/255, zp=-128)
  use_fast_quant = (fabsf(input_tensor->params.scale - (1.0f / 255.0f)) < 1e-5f) &&
                   (input_tensor->params.zero_point == -128);

  Serial.printf("TFLM ready! Arena used: %u / %u bytes | fast_quant=%d\n",
                static_cast<unsigned>(interpreter->arena_used_bytes()),
                static_cast<unsigned>(kTensorArenaSize),
                use_fast_quant ? 1 : 0);
  return true;
}

void setup() {
  Serial.begin(115200);
  delay(800);
  Serial.println("\n=== ESP32-CAM FOMO Face (Fast Mode) ===");

  web_ready = initWiFiAndServer();

  if (!initCamera()) {
    while (true)
      delay(1000);
  }
  if (!initTFLM()) {
    while (true)
      delay(1000);
  }

  for (int i = 0; i < 3; i++) {
    camera_fb_t *fb = esp_camera_fb_get();
    if (fb)
      esp_camera_fb_return(fb);
    delay(60);
  }
  Serial.printf("Running (threshold=%.2f)...\n", kDetectThreshold);
}

void loop() {
  if (web_ready) {
    server.handleClient();
  }

  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) {
    delay(50);
    return;
  }

  const int num_pixels = kImgSize * kImgSize;
  if (fb->len < static_cast<size_t>(num_pixels) * 2) {
    esp_camera_fb_return(fb);
    delay(50);
    return;
  }

  // Unpack big-endian 96x96 RGB565 -> BGR (for fmt2jpg) + int8 RGB (for TFLM)
  const uint8_t *buf = fb->buf;
  int8_t *in_data = input_tensor->data.int8;
  const float in_scale = input_tensor->params.scale;
  const int32_t in_zp = input_tensor->params.zero_point;

  if (use_fast_quant) {
    for (int i = 0; i < num_pixels; i++) {
      const uint16_t pix =
          (static_cast<uint16_t>(buf[i * 2]) << 8) | buf[i * 2 + 1];
      const uint8_t r5 = (pix >> 11) & 0x1F;
      const uint8_t g6 = (pix >> 5) & 0x3F;
      const uint8_t b5 = pix & 0x1F;
      const uint8_t r = (r5 << 3) | (r5 >> 2);
      const uint8_t g = (g6 << 2) | (g6 >> 4);
      const uint8_t b = (b5 << 3) | (b5 >> 2);

      const int o = i * 3;
      bgr_96[o + 0] = b;
      bgr_96[o + 1] = g;
      bgr_96[o + 2] = r;

      in_data[o + 0] = static_cast<int8_t>(static_cast<int>(r) - 128);
      in_data[o + 1] = static_cast<int8_t>(static_cast<int>(g) - 128);
      in_data[o + 2] = static_cast<int8_t>(static_cast<int>(b) - 128);
    }
  } else {
    for (int i = 0; i < num_pixels; i++) {
      const uint16_t pix =
          (static_cast<uint16_t>(buf[i * 2]) << 8) | buf[i * 2 + 1];
      const uint8_t r5 = (pix >> 11) & 0x1F;
      const uint8_t g6 = (pix >> 5) & 0x3F;
      const uint8_t b5 = pix & 0x1F;
      const uint8_t r = (r5 << 3) | (r5 >> 2);
      const uint8_t g = (g6 << 2) | (g6 >> 4);
      const uint8_t b = (b5 << 3) | (b5 >> 2);

      const int o = i * 3;
      bgr_96[o + 0] = b;
      bgr_96[o + 1] = g;
      bgr_96[o + 2] = r;

      const uint8_t rgb[3] = {r, g, b};
      for (int c = 0; c < 3; c++) {
        int32_t q = static_cast<int32_t>(roundf((rgb[c] / 255.0f) / in_scale + in_zp));
        if (q < -128)
          q = -128;
        if (q > 127)
          q = 127;
        in_data[o + c] = static_cast<int8_t>(q);
      }
    }
  }
  esp_camera_fb_return(fb);
  has_frame = true;

  if (web_ready) {
    server.handleClient();
  }

  const uint32_t t0 = millis();
  if (interpreter->Invoke() != kTfLiteOk) {
    delay(200);
    return;
  }
  const uint32_t infer_ms = millis() - t0;

  // Instant threshold check (no multi-frame EMA lag) using precomputed int8 threshold
  const float out_scale = output_tensor->params.scale;
  const int32_t out_zp = output_tensor->params.zero_point;
  const int32_t q_thresh = static_cast<int32_t>(ceilf(kDetectThreshold / out_scale + out_zp));
  const int8_t *out_data = output_tensor->data.int8;

  bool detected = false;
  int8_t peak_q = -128;
  constexpr int kNumCells = kGridSize * kGridSize;
  for (int i = 0; i < kNumCells; i++) {
    const int8_t q = out_data[i * 2 + 1];
    if (q > peak_q)
      peak_q = q;
    if (q >= q_thresh)
      detected = true;
  }
  last_detected = detected;

  // Print only on state change or every kSerialIntervalMs (no blocking heatmap)
  const uint32_t now = millis();
  if (detected != prev_serial_detected || (now - last_serial_ms) >= kSerialIntervalMs) {
    const float peak_p = (static_cast<int32_t>(peak_q) - out_zp) * out_scale;
    Serial.printf("[%4lums] %s (peak=%.2f)\n",
                  static_cast<unsigned long>(infer_ms),
                  detected ? "FACE DETECTED" : "no face      ", peak_p);
    prev_serial_detected = detected;
    last_serial_ms = now;
  }

  if (web_ready) {
    server.handleClient();
    yield();
  } else {
    delay(50);
  }
}
