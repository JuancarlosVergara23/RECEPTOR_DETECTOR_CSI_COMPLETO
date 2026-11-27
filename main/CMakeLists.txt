idf_component_register(SRCS "main.c" "csi_filter.c" "oled_display.c"
                    INCLUDE_DIRS "."
                    PRIV_REQUIRES esp_wifi esp_netif esp_event nvs_flash lwip esp_timer csi_preproc
                                  csi_classifier esp_driver_i2c)
