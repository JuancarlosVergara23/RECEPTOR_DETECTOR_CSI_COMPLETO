/*
 * Pantalla OLED 0.96" SSD1306 (128x64, I2C): estado de la habitación y del enlace CSI.
 *
 * Las funciones oled_display_set_* / note_* solo escriben variables: se pueden llamar desde
 * cualquier tarea (no desde el callback CSI del driver Wi-Fi). Una tarea propia de baja
 * prioridad redibuja la pantalla 4 veces por segundo. Si la pantalla no responde, el resto
 * del firmware sigue funcionando igual.
 */
#pragma once

#include <stdbool.h>
#include <stdint.h>

/* Inicializa I2C + SSD1306 y arranca la tarea de refresco (no hace nada si está desactivada). */
void oled_display_start(void);

/* Estado de la asociación Wi-Fi con el router (transmisor). channel: canal Wi-Fi o 0. */
void oled_display_set_wifi(bool connected, uint8_t channel);

/* Se llama por cada trama CSI válida del router: alimenta el indicador de enlace. */
void oled_display_note_csi(int8_t rssi);

/* Última decisión del clasificador. state: CSI_CLF_STATE_* (-1 desconocido, 0 vacío, 1 ocupado). */
void oled_display_set_room(int8_t state, bool score_valid, float score);
