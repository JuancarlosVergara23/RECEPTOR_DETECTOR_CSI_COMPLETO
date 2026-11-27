/*
 * Driver mínimo SSD1306 128x64 por I2C (API i2c_master de ESP-IDF) + pantalla de estado.
 *
 *   +------------------------------+
 *   | [#] CSI OK            98/s   |  <- enlace receptor <-> transmisor (router)
 *   | RSSI -45 dBm      canal 36   |
 *   |------------------------------|
 *   |                              |
 *   |          OCUPADO             |  <- estado de la habitación (clasificador)
 *   |                              |
 *   | score +1.23                * |  <- puntuación SVM y latido (la pantalla está viva)
 *   +------------------------------+
 *
 * Enlace:
 *   SIN WIFI   : no está asociado al router.
 *   SIN CSI    : asociado, pero no llega CSI del router desde hace > LINK_TIMEOUT_MS.
 *   CSI DEBIL  : llega CSI, pero a menos de la mitad de CONFIG_CSI_PING_HZ.
 *   CSI OK     : llega CSI a la tasa esperada -> el receptor está extrayendo CSI.
 */
#include "oled_display.h"

#include <stdio.h>
#include <string.h>

#include "driver/i2c_master.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#ifdef CONFIG_CSI_OLED_ENABLE

static const char *TAG = "oled";

#define OLED_W              128
#define OLED_H              64
#define OLED_PAGES          (OLED_H / 8)
#define OLED_REFRESH_MS     250
#define OLED_I2C_TIMEOUT_MS 100
#define LINK_TIMEOUT_MS     2000    /* sin CSI durante este tiempo -> "SIN CSI" */
#define RATE_WINDOW_MS      1000    /* ventana para medir tramas CSI por segundo */

/* ------------------------------------------------------------------ estado compartido */

static volatile bool s_wifi_connected;
static volatile uint8_t s_channel;
static volatile uint32_t s_csi_count;       /* tramas CSI acumuladas */
static volatile uint32_t s_csi_last_ms;     /* instante de la última trama CSI */
static volatile int8_t s_rssi;
static volatile int8_t s_room_state = -1;   /* CSI_CLF_STATE_UNKNOWN */
static volatile bool s_score_valid;
static volatile float s_score;

static uint32_t now_ms(void)
{
    return (uint32_t)(esp_timer_get_time() / 1000);
}

void oled_display_set_wifi(bool connected, uint8_t channel)
{
    s_wifi_connected = connected;
    s_channel = channel;
}

void oled_display_note_csi(int8_t rssi)
{
    s_rssi = rssi;
    s_csi_last_ms = now_ms();
    s_csi_count++;
}

void oled_display_set_room(int8_t state, bool score_valid, float score)
{
    s_score = score;
    s_score_valid = score_valid;
    s_room_state = state;
}

/* ------------------------------------------------------------------ fuente 5x7 (ASCII 0x20-0x7E) */

/* Cada carácter: 5 columnas, bit 0 = fila superior. */
static const uint8_t s_font5x7[95][5] = {
    {0x00, 0x00, 0x00, 0x00, 0x00}, {0x00, 0x00, 0x5F, 0x00, 0x00}, {0x00, 0x07, 0x00, 0x07, 0x00}, /*  !" */
    {0x14, 0x7F, 0x14, 0x7F, 0x14}, {0x24, 0x2A, 0x7F, 0x2A, 0x12}, {0x23, 0x13, 0x08, 0x64, 0x62}, /* #$% */
    {0x36, 0x49, 0x55, 0x22, 0x50}, {0x00, 0x05, 0x03, 0x00, 0x00}, {0x00, 0x1C, 0x22, 0x41, 0x00}, /* &'( */
    {0x00, 0x41, 0x22, 0x1C, 0x00}, {0x08, 0x2A, 0x1C, 0x2A, 0x08}, {0x08, 0x08, 0x3E, 0x08, 0x08}, /* )*+ */
    {0x00, 0x50, 0x30, 0x00, 0x00}, {0x08, 0x08, 0x08, 0x08, 0x08}, {0x00, 0x60, 0x60, 0x00, 0x00}, /* ,-. */
    {0x20, 0x10, 0x08, 0x04, 0x02}, {0x3E, 0x51, 0x49, 0x45, 0x3E}, {0x00, 0x42, 0x7F, 0x40, 0x00}, /* /01 */
    {0x42, 0x61, 0x51, 0x49, 0x46}, {0x21, 0x41, 0x45, 0x4B, 0x31}, {0x18, 0x14, 0x12, 0x7F, 0x10}, /* 234 */
    {0x27, 0x45, 0x45, 0x45, 0x39}, {0x3C, 0x4A, 0x49, 0x49, 0x30}, {0x01, 0x71, 0x09, 0x05, 0x03}, /* 567 */
    {0x36, 0x49, 0x49, 0x49, 0x36}, {0x06, 0x49, 0x49, 0x29, 0x1E}, {0x00, 0x36, 0x36, 0x00, 0x00}, /* 89: */
    {0x00, 0x56, 0x36, 0x00, 0x00}, {0x08, 0x14, 0x22, 0x41, 0x00}, {0x14, 0x14, 0x14, 0x14, 0x14}, /* ;<= */
    {0x00, 0x41, 0x22, 0x14, 0x08}, {0x02, 0x01, 0x51, 0x09, 0x06}, {0x32, 0x49, 0x79, 0x41, 0x3E}, /* >?@ */
    {0x7E, 0x11, 0x11, 0x11, 0x7E}, {0x7F, 0x49, 0x49, 0x49, 0x36}, {0x3E, 0x41, 0x41, 0x41, 0x22}, /* ABC */
    {0x7F, 0x41, 0x41, 0x22, 0x1C}, {0x7F, 0x49, 0x49, 0x49, 0x41}, {0x7F, 0x09, 0x09, 0x01, 0x01}, /* DEF */
    {0x3E, 0x41, 0x41, 0x51, 0x32}, {0x7F, 0x08, 0x08, 0x08, 0x7F}, {0x00, 0x41, 0x7F, 0x41, 0x00}, /* GHI */
    {0x20, 0x40, 0x41, 0x3F, 0x01}, {0x7F, 0x08, 0x14, 0x22, 0x41}, {0x7F, 0x40, 0x40, 0x40, 0x40}, /* JKL */
    {0x7F, 0x02, 0x04, 0x02, 0x7F}, {0x7F, 0x04, 0x08, 0x10, 0x7F}, {0x3E, 0x41, 0x41, 0x41, 0x3E}, /* MNO */
    {0x7F, 0x09, 0x09, 0x09, 0x06}, {0x3E, 0x41, 0x51, 0x21, 0x5E}, {0x7F, 0x09, 0x19, 0x29, 0x46}, /* PQR */
    {0x46, 0x49, 0x49, 0x49, 0x31}, {0x01, 0x01, 0x7F, 0x01, 0x01}, {0x3F, 0x40, 0x40, 0x40, 0x3F}, /* STU */
    {0x1F, 0x20, 0x40, 0x20, 0x1F}, {0x7F, 0x20, 0x18, 0x20, 0x7F}, {0x63, 0x14, 0x08, 0x14, 0x63}, /* VWX */
    {0x03, 0x04, 0x78, 0x04, 0x03}, {0x61, 0x51, 0x49, 0x45, 0x43}, {0x00, 0x7F, 0x41, 0x41, 0x00}, /* YZ[ */
    {0x02, 0x04, 0x08, 0x10, 0x20}, {0x00, 0x41, 0x41, 0x7F, 0x00}, {0x04, 0x02, 0x01, 0x02, 0x04}, /* \]^ */
    {0x40, 0x40, 0x40, 0x40, 0x40}, {0x00, 0x01, 0x02, 0x04, 0x00}, {0x20, 0x54, 0x54, 0x54, 0x78}, /* _`a */
    {0x7F, 0x48, 0x44, 0x44, 0x38}, {0x38, 0x44, 0x44, 0x44, 0x20}, {0x38, 0x44, 0x44, 0x48, 0x7F}, /* bcd */
    {0x38, 0x54, 0x54, 0x54, 0x18}, {0x08, 0x7E, 0x09, 0x01, 0x02}, {0x08, 0x14, 0x54, 0x54, 0x3C}, /* efg */
    {0x7F, 0x08, 0x04, 0x04, 0x78}, {0x00, 0x44, 0x7D, 0x40, 0x00}, {0x20, 0x40, 0x44, 0x3D, 0x00}, /* hij */
    {0x00, 0x7F, 0x10, 0x28, 0x44}, {0x00, 0x41, 0x7F, 0x40, 0x00}, {0x7C, 0x04, 0x18, 0x04, 0x78}, /* klm */
    {0x7C, 0x08, 0x04, 0x04, 0x78}, {0x38, 0x44, 0x44, 0x44, 0x38}, {0x7C, 0x14, 0x14, 0x14, 0x08}, /* nop */
    {0x08, 0x14, 0x14, 0x18, 0x7C}, {0x7C, 0x08, 0x04, 0x04, 0x08}, {0x48, 0x54, 0x54, 0x54, 0x20}, /* qrs */
    {0x04, 0x3F, 0x44, 0x40, 0x20}, {0x3C, 0x40, 0x40, 0x20, 0x7C}, {0x1C, 0x20, 0x40, 0x20, 0x1C}, /* tuv */
    {0x3C, 0x40, 0x30, 0x40, 0x3C}, {0x44, 0x28, 0x10, 0x28, 0x44}, {0x0C, 0x50, 0x50, 0x50, 0x3C}, /* wxy */
    {0x44, 0x64, 0x54, 0x4C, 0x44}, {0x00, 0x08, 0x36, 0x41, 0x00}, {0x00, 0x00, 0x7F, 0x00, 0x00}, /* z{| */
    {0x00, 0x41, 0x36, 0x08, 0x00}, {0x08, 0x04, 0x08, 0x10, 0x08},                                 /* }~  */
};

/* ------------------------------------------------------------------ framebuffer */

/* Byte 0 = 0x40 (control: "siguen datos"), luego 8 páginas x 128 columnas. */
static uint8_t s_tx[1 + OLED_W * OLED_PAGES];
static uint8_t *const s_fb = &s_tx[1];

static void fb_clear(void)
{
    memset(s_fb, 0, OLED_W * OLED_PAGES);
}

static void fb_pixel(int x, int y)
{
    if (x >= 0 && x < OLED_W && y >= 0 && y < OLED_H) {
        s_fb[x + (y / 8) * OLED_W] |= (uint8_t)(1u << (y & 7));
    }
}

static void fb_fill_rect(int x, int y, int w, int h)
{
    for (int j = y; j < y + h; j++) {
        for (int i = x; i < x + w; i++) {
            fb_pixel(i, j);
        }
    }
}

static void fb_rect(int x, int y, int w, int h)
{
    fb_fill_rect(x, y, w, 1);
    fb_fill_rect(x, y + h - 1, w, 1);
    fb_fill_rect(x, y, 1, h);
    fb_fill_rect(x + w - 1, y, 1, h);
}

static void fb_char(int x, int y, char c, int scale)
{
    if (c < 0x20 || c > 0x7E) {
        c = '?';
    }
    const uint8_t *g = s_font5x7[c - 0x20];
    for (int col = 0; col < 5; col++) {
        for (int row = 0; row < 7; row++) {
            if (g[col] & (1u << row)) {
                fb_fill_rect(x + col * scale, y + row * scale, scale, scale);
            }
        }
    }
}

static int text_width(const char *s, int scale)
{
    const int n = (int)strlen(s);
    return n ? n * 6 * scale - scale : 0;
}

static void fb_text(int x, int y, const char *s, int scale)
{
    for (; *s; s++, x += 6 * scale) {
        fb_char(x, y, *s, scale);
    }
}

static void fb_text_right(int y, const char *s)
{
    fb_text(OLED_W - text_width(s, 1), y, s, 1);
}

/* Texto centrado en una franja [y0, y0+h), con la escala más grande que quepa (máx. 3). */
static void fb_text_big_centered(int y0, int h, const char *s)
{
    int scale = 3;
    while (scale > 1 && (text_width(s, scale) > OLED_W || 7 * scale > h)) {
        scale--;
    }
    fb_text((OLED_W - text_width(s, scale)) / 2, y0 + (h - 7 * scale) / 2, s, scale);
}

/* ------------------------------------------------------------------ SSD1306 */

static i2c_master_bus_handle_t s_bus;
static i2c_master_dev_handle_t s_dev;

static esp_err_t ssd1306_cmds(const uint8_t *cmds, size_t n)
{
    uint8_t buf[32];
    if (n + 1 > sizeof(buf)) {
        return ESP_ERR_INVALID_SIZE;
    }
    buf[0] = 0x00;                              /* control: "siguen comandos" */
    memcpy(&buf[1], cmds, n);
    return i2c_master_transmit(s_dev, buf, n + 1, OLED_I2C_TIMEOUT_MS);
}

static esp_err_t ssd1306_init(void)
{
    static const uint8_t init_seq[] = {
        0xAE,               /* display off */
        0xD5, 0x80,         /* reloj interno */
        0xA8, 0x3F,         /* multiplex 64 filas */
        0xD3, 0x00,         /* sin desplazamiento vertical */
        0x40,               /* línea de inicio 0 */
        0x8D, 0x14,         /* charge pump activado (módulos de 3,3 V) */
        0x20, 0x00,         /* direccionamiento horizontal */
        0xA1,               /* columnas espejadas (orientación normal del módulo) */
        0xC8,               /* barrido COM invertido */
        0xDA, 0x12,         /* configuración de pines COM para 128x64 */
        0x81, 0xCF,         /* contraste */
        0xD9, 0xF1,         /* precarga */
        0xDB, 0x40,         /* VCOMH */
        0xA4,               /* mostrar la RAM */
        0xA6,               /* no invertido */
        0x2E,               /* sin scroll */
        0xAF,               /* display on */
    };
    return ssd1306_cmds(init_seq, sizeof(init_seq));
}

static esp_err_t ssd1306_flush(void)
{
    static const uint8_t window[] = {
        0x21, 0x00, OLED_W - 1,         /* columnas 0..127 */
        0x22, 0x00, OLED_PAGES - 1,     /* páginas 0..7 */
    };
    esp_err_t err = ssd1306_cmds(window, sizeof(window));
    if (err == ESP_OK) {
        s_tx[0] = 0x40;
        err = i2c_master_transmit(s_dev, s_tx, sizeof(s_tx), OLED_I2C_TIMEOUT_MS);
    }
    return err;
}

static esp_err_t oled_hw_init(void)
{
    i2c_master_bus_config_t bus_cfg = {
        .i2c_port = -1,                         /* cualquier controlador libre */
        .sda_io_num = CONFIG_CSI_OLED_SDA_GPIO,
        .scl_io_num = CONFIG_CSI_OLED_SCL_GPIO,
        .clk_source = I2C_CLK_SRC_DEFAULT,
        .glitch_ignore_cnt = 7,
        .flags.enable_internal_pullup = true,   /* la mayoría de módulos ya traen pull-ups */
    };
    esp_err_t err = i2c_new_master_bus(&bus_cfg, &s_bus);
    if (err != ESP_OK) {
        return err;
    }

    /* Los módulos SSD1306 usan 0x3C (lo normal) o 0x3D según un puente en la placa */
    uint16_t addr = 0;
    static const uint16_t candidates[] = { 0x3C, 0x3D };
    for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); i++) {
        if (i2c_master_probe(s_bus, candidates[i], OLED_I2C_TIMEOUT_MS) == ESP_OK) {
            addr = candidates[i];
            break;
        }
    }
    if (!addr) {
        ESP_LOGW(TAG, "No se encontró la pantalla en 0x3C/0x3D (SDA=GPIO%d, SCL=GPIO%d): revisa el cableado",
                 CONFIG_CSI_OLED_SDA_GPIO, CONFIG_CSI_OLED_SCL_GPIO);
        i2c_del_master_bus(s_bus);
        return ESP_ERR_NOT_FOUND;
    }

    i2c_device_config_t dev_cfg = {
        .dev_addr_length = I2C_ADDR_BIT_LEN_7,
        .device_address = addr,
        .scl_speed_hz = CONFIG_CSI_OLED_I2C_HZ,
    };
    err = i2c_master_bus_add_device(s_bus, &dev_cfg, &s_dev);
    if (err == ESP_OK) {
        err = ssd1306_init();
    }
    if (err == ESP_OK) {
        ESP_LOGI(TAG, "SSD1306 en 0x%02X (SDA=GPIO%d, SCL=GPIO%d, %d Hz)", addr,
                 CONFIG_CSI_OLED_SDA_GPIO, CONFIG_CSI_OLED_SCL_GPIO, CONFIG_CSI_OLED_I2C_HZ);
    }
    return err;
}

/* ------------------------------------------------------------------ pantalla de estado */

typedef enum {
    LINK_NO_WIFI,
    LINK_NO_CSI,
    LINK_WEAK,
    LINK_OK,
} link_state_t;

static void draw_screen(link_state_t link, uint32_t rate, bool blink)
{
    char buf[24];

    fb_clear();

    /* --- Franja superior: enlace receptor <-> transmisor ------------------------------- */
    /* Indicador: cuadro lleno = CSI OK; hueco = débil; parpadeando = sin enlace */
    if (link == LINK_OK) {
        fb_fill_rect(0, 0, 7, 7);
    } else if (link == LINK_WEAK || blink) {
        fb_rect(0, 0, 7, 7);
    }
    static const char *const link_txt[] = { "SIN WIFI", "SIN CSI", "CSI DEBIL", "CSI OK" };
    fb_text(10, 0, link_txt[link], 1);
    if (link >= LINK_WEAK) {
        snprintf(buf, sizeof(buf), "%u/s", (unsigned)rate);
        fb_text_right(0, buf);
    }

    if (link == LINK_NO_WIFI) {
        fb_text(0, 9, "buscando router...", 1);
    } else {
        if (link >= LINK_WEAK) {
            snprintf(buf, sizeof(buf), "RSSI %d dBm", s_rssi);
            fb_text(0, 9, buf, 1);
        } else {
            fb_text(0, 9, "router no responde", 1);
        }
        if (link >= LINK_WEAK) {
            snprintf(buf, sizeof(buf), "ch%u", s_channel);
            fb_text_right(9, buf);
        }
    }
    fb_fill_rect(0, 18, OLED_W, 1);

    /* --- Centro: estado de la habitación ------------------------------------------------- */
#ifdef CONFIG_CSI_CLASSIFIER
    const int8_t room = s_room_state;
    if (link < LINK_WEAK) {
        fb_text_big_centered(20, 34, "SIN DATOS");
    } else if (room == 1) {
        fb_text_big_centered(20, 34, "OCUPADO");
    } else if (room == 0) {
        fb_text_big_centered(20, 34, "VACIO");
    } else {
        fb_text_big_centered(20, 34, "CALIBRANDO");
    }

    /* --- Pie: puntuación de la SVM ------------------------------------------------------ */
    if (link >= LINK_WEAK && s_score_valid) {
        snprintf(buf, sizeof(buf), "score %+.2f", (double)s_score);
        fb_text(0, 56, buf, 1);
    } else if (link >= LINK_WEAK && room >= 0) {
        fb_text(0, 56, "perdiendo tramas", 1);
    }
#else
    fb_text_big_centered(20, 34, "SIN CLASIF.");
#endif

    /* Latido: confirma que la pantalla se sigue actualizando */
    if (blink) {
        fb_fill_rect(OLED_W - 3, OLED_H - 3, 3, 3);
    }
}

static void oled_task(void *arg)
{
    const uint32_t ok_rate = (CONFIG_CSI_PING_HZ + 1) / 2;  /* mitad de la tasa esperada */
    uint32_t rate = 0;
    uint32_t win_start_ms = now_ms();
    uint32_t win_start_count = s_csi_count;
    bool blink = false;
    int fail_streak = 0;

    while (1) {
        const uint32_t t = now_ms();

        /* Tramas CSI por segundo, medidas sobre ventanas de RATE_WINDOW_MS */
        if (t - win_start_ms >= RATE_WINDOW_MS) {
            const uint32_t count = s_csi_count;
            rate = (count - win_start_count) * 1000 / (t - win_start_ms);
            win_start_ms = t;
            win_start_count = count;
        }

        link_state_t link;
        if (!s_wifi_connected) {
            link = LINK_NO_WIFI;
        } else if (s_csi_count == 0 || t - s_csi_last_ms > LINK_TIMEOUT_MS) {
            link = LINK_NO_CSI;
        } else if (rate < ok_rate) {
            link = LINK_WEAK;
        } else {
            link = LINK_OK;
        }

        blink = !blink;
        draw_screen(link, rate, blink);

        if (ssd1306_flush() != ESP_OK) {
            /* Pantalla desconectada o ruido en el bus: reintenta reinicializar cada ~2 s */
            if (++fail_streak % 8 == 1) {
                ESP_LOGW(TAG, "Error escribiendo en la pantalla, reintentando");
            }
            if (fail_streak % 8 == 0) {
                ssd1306_init();
            }
        } else {
            fail_streak = 0;
        }

        vTaskDelay(pdMS_TO_TICKS(OLED_REFRESH_MS));
    }
}

void oled_display_start(void)
{
    if (oled_hw_init() != ESP_OK) {
        ESP_LOGW(TAG, "Pantalla desactivada; la captura CSI continúa sin ella");
        return;
    }
    xTaskCreate(oled_task, "oled", 3072, NULL, 2, NULL);
}

#else /* !CONFIG_CSI_OLED_ENABLE */

void oled_display_start(void) {}
void oled_display_set_wifi(bool connected, uint8_t channel) { (void)connected; (void)channel; }
void oled_display_note_csi(int8_t rssi) { (void)rssi; }
void oled_display_set_room(int8_t state, bool score_valid, float score)
{
    (void)state;
    (void)score_valid;
    (void)score;
}

#endif /* CONFIG_CSI_OLED_ENABLE */
