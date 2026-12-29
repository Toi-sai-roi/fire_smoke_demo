// Nut IoT canh bao chay rung (mo phong Wokwi) + nhan ket qua AI tu laptop qua MQTT
#include <WiFi.h>
#include <PubSubClient.h>
#include <DHTesp.h>
#include <OneWire.h>
#include <DallasTemperature.h>
#include <LiquidCrystal_I2C.h>

// ---------- Chan ----------
const int PIN_DHT      = 15;
const int PIN_DS18B20  = 4;
const int PIN_MQ2_DO   = 34;
const int PIN_LED_XANH = 25;
const int PIN_LED_VANG = 26;
const int PIN_LED_DO   = 27;
const int PIN_COI      = 14;

// ---------- Nguong / tham so ----------
const float NGUONG_VANG = 40.0;   // >= ngay la "can chu y"
const float NGUONG_DO   = 55.0;   // >= ngay la "nghi van" du khong co tin hieu khac
const int   MQ2_ACTIVE  = HIGH;   // neu MQ-2 trong Wokwi bao nguoc thi doi thanh LOW
const int   MQ2_SO_LAN  = 3;      // so lan doc lien tiep moi tinh la co khoi
const unsigned long CHU_KY_MS     = 2000;
const unsigned long AI_HET_HAN_MS = 5000;  // qua 5s khong nhan lenh AI thi coi nhu het bao

// ---------- WiFi / MQTT ----------
const char* WIFI_SSID  = "Wokwi-GUEST";
const char* MQTT_HOST  = "test.mosquitto.org";
const int   MQTT_PORT  = 1883;
const char* TOPIC_DATA = "tung-fire-ml/node01/data";  // ESP32 -> broker
const char* TOPIC_AI   = "tung-fire-ml/node01/ai";    // laptop -> ESP32 ("fire"/"smoke"/"normal")

DHTesp dht;
OneWire oneWire(PIN_DS18B20);
DallasTemperature ds18b20(&oneWire);
LiquidCrystal_I2C lcd(0x27, 16, 2);
WiFiClient wifiClient;
PubSubClient mqtt(wifiClient);

int mq2Dem = 0;
bool daNhanAi = false;
unsigned long lanNhanAiMs = 0;
unsigned long lanDocMs = 0;
unsigned long lanThuMqttMs = 0;

bool aiDangBao() {
  return daNhanAi && (millis() - lanNhanAiMs < AI_HET_HAN_MS);
}

void onMqtt(char* topic, byte* payload, unsigned int len) {
  String msg;
  for (unsigned int i = 0; i < len; i++) msg += (char)payload[i];
  msg.toLowerCase();
  Serial.println("[MQTT] nhan lenh AI: " + msg);
  if (msg.indexOf("fire") >= 0 || msg.indexOf("smoke") >= 0) {
    daNhanAi = true;
    lanNhanAiMs = millis();
  } else {
    daNhanAi = false;  // "normal" hoac thu khac
  }
}

void ketNoiMqtt() {
  if (WiFi.status() != WL_CONNECTED || mqtt.connected()) return;
  if (millis() - lanThuMqttMs < 5000 && lanThuMqttMs != 0) return;
  lanThuMqttMs = millis();
  String id = "esp32-fire-" + String((uint32_t)esp_random(), HEX);
  Serial.print("[MQTT] dang noi broker... ");
  if (mqtt.connect(id.c_str())) {
    mqtt.subscribe(TOPIC_AI);
    Serial.println("OK");
  } else {
    Serial.printf("that bai (rc=%d)\n", mqtt.state());
  }
}

void hienLcd(bool dhtOk, float t, float h, const char* tt) {
  char dong1[17], dong2[17];
  if (dhtOk) snprintf(dong1, sizeof(dong1), "T:%.1fC H:%.0f%%", t, h);
  else       snprintf(dong1, sizeof(dong1), "T:--  H:--");

  const char* nhan = "BINH THUONG";
  if (!strcmp(tt, "CAN_CHU_Y")) nhan = "CAN CHU Y";
  else if (!strcmp(tt, "NGHI_VAN")) nhan = "NGHI VAN CHAY!";
  else if (!strcmp(tt, "LOI_DU_LIEU")) nhan = "LOI CAM BIEN";
  snprintf(dong2, sizeof(dong2), "%s", nhan);

  char out1[17], out2[17];
  snprintf(out1, sizeof(out1), "%-16s", dong1);
  snprintf(out2, sizeof(out2), "%-16s", dong2);
  lcd.setCursor(0, 0); lcd.print(out1);
  lcd.setCursor(0, 1); lcd.print(out2);
}

void docVaXuLy() {
  // --- doc cam bien ---
  TempAndHumidity d = dht.getTempAndHumidity();
  bool dhtOk = (dht.getStatus() == DHTesp::ERROR_NONE);
  ds18b20.requestTemperatures();
  float t2 = ds18b20.getTempCByIndex(0);
  bool dsOk = (t2 != DEVICE_DISCONNECTED_C);

  float tMax = -100;
  if (dhtOk) tMax = d.temperature;
  if (dsOk && t2 > tMax) tMax = t2;
  bool loi = !dhtOk && !dsOk;

  bool mq = (digitalRead(PIN_MQ2_DO) == MQ2_ACTIVE);
  mq2Dem = mq ? mq2Dem + 1 : 0;

  // --- ket hop tin hieu ---
  bool nong    = !loi && tMax >= NGUONG_VANG;
  bool ratNong = !loi && tMax >= NGUONG_DO;
  bool khi     = mq2Dem >= MQ2_SO_LAN;
  bool ai      = aiDangBao();
  int tinHieu  = (int)nong + (int)khi + (int)ai;

  const char* tt;
  if (ratNong || tinHieu >= 2) tt = "NGHI_VAN";
  else if (tinHieu == 1)       tt = "CAN_CHU_Y";
  else if (loi)                tt = "LOI_DU_LIEU";
  else                         tt = "BINH_THUONG";

  // --- dau ra ---
  digitalWrite(PIN_LED_XANH, !strcmp(tt, "BINH_THUONG"));
  digitalWrite(PIN_LED_VANG, !strcmp(tt, "CAN_CHU_Y") || !strcmp(tt, "LOI_DU_LIEU"));
  digitalWrite(PIN_LED_DO,   !strcmp(tt, "NGHI_VAN"));
  if (!strcmp(tt, "NGHI_VAN")) tone(PIN_COI, 1000);
  else noTone(PIN_COI);
  hienLcd(dhtOk, d.temperature, d.humidity, tt);

  // --- ban tin ---
  char json[300];
  snprintf(json, sizeof(json),
    "{\"node\":\"ESP32_01\",\"uptime_s\":%lu,\"nhiet_do\":%.1f,\"do_am\":%.1f,"
    "\"nhiet_ds18b20\":%.1f,\"mq2_digital\":%d,\"mq2_dem\":%d,\"ai\":%s,\"trang_thai\":\"%s\"}",
    millis() / 1000, dhtOk ? d.temperature : -1.0f, dhtOk ? d.humidity : -1.0f,
    dsOk ? t2 : -1.0f, mq ? 1 : 0, mq2Dem, ai ? "true" : "false", tt);

  Serial.println("-----");
  Serial.printf("TRANG THAI: %s (chua phai ket luan chay rung)\n", tt);
  Serial.printf("Wi-Fi: %s | MQTT: %s\n",
                WiFi.status() == WL_CONNECTED ? "OK" : "MAT",
                mqtt.connected() ? "OK" : "MAT");
  Serial.println(json);

  if (mqtt.connected()) {
    bool ok = mqtt.publish(TOPIC_DATA, json);
    Serial.println(ok ? "[MQTT] da gui" : "[MQTT] gui that bai");
  } else {
    Serial.println("[MQTT] chua gui duoc");
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_MQ2_DO, INPUT);
  pinMode(PIN_LED_XANH, OUTPUT);
  pinMode(PIN_LED_VANG, OUTPUT);
  pinMode(PIN_LED_DO, OUTPUT);
  pinMode(PIN_COI, OUTPUT);

  dht.setup(PIN_DHT, DHTesp::DHT22);
  ds18b20.begin();
  Wire.begin(21, 22);
  lcd.init();
  lcd.backlight();
  lcd.setCursor(0, 0); lcd.print("CANH BAO CHAY");
  lcd.setCursor(0, 1); lcd.print("DANG KHOI DONG");

  WiFi.begin(WIFI_SSID, "", 6);
  mqtt.setServer(MQTT_HOST, MQTT_PORT);
  mqtt.setCallback(onMqtt);
  mqtt.setBufferSize(512);
  Serial.println("Nut IoT canh bao chay rung - ESP32/DHT22/DS18B20/MQ2/MQTT");
}

void loop() {
  ketNoiMqtt();
  mqtt.loop();
  if (millis() - lanDocMs >= CHU_KY_MS) {
    lanDocMs = millis();
    docVaXuLy();
  }
  delay(20);
}