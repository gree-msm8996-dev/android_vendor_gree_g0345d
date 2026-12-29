# G0345D vendor package (mainline bring-up).
PRODUCT_SOONG_NAMESPACES += vendor/gree/g0345d

# NXP PN548 NCI HAL from stock G0345D.  The generic HIDL 1.0 NFC service
# loads /vendor/lib64/hw/nfc_nci.gree.default.so through ro.hardware.nfc_nci.
PRODUCT_PACKAGES += \
    nfc_nci.gree.default

PRODUCT_COPY_FILES += \
    vendor/gree/g0345d/proprietary/vendor/firmware/libpn548ad_fw.so:$(TARGET_COPY_OUT_VENDOR)/firmware/libpn548ad_fw.so
