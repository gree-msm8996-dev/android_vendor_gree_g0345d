# G0345D vendor package (mainline bring-up).
PRODUCT_SOONG_NAMESPACES += vendor/gree/g0345d

# NXP PN548 NCI HAL from stock G0345D.  The generic HIDL 1.0 NFC service
# loads /vendor/lib64/hw/nfc_nci.gree.default.so through ro.hardware.nfc_nci.
PRODUCT_PACKAGES += \
    nfc_nci.gree.default

PRODUCT_COPY_FILES += \
    vendor/gree/g0345d/proprietary/vendor/firmware/libpn548ad_fw.so:$(TARGET_COPY_OUT_VENDOR)/firmware/libpn548ad_fw.so

# Goodix Fingerprint & QSEECom proprietary blobs from stock G0345D.
PRODUCT_COPY_FILES += \
    vendor/gree/g0345d/proprietary/vendor/bin/qseecomd:$(TARGET_COPY_OUT_VENDOR)/bin/qseecomd \
    vendor/gree/g0345d/proprietary/vendor/bin/gx_fpd:$(TARGET_COPY_OUT_VENDOR)/bin/gx_fpd \
    vendor/gree/g0345d/proprietary/vendor/bin/gx_fp_authd:$(TARGET_COPY_OUT_VENDOR)/bin/gx_fp_authd \
    vendor/gree/g0345d/proprietary/vendor/lib64/hw/fingerprint.qcom.so:$(TARGET_COPY_OUT_VENDOR)/lib64/hw/fingerprint.qcom.so \
    vendor/gree/g0345d/proprietary/vendor/lib64/hw/gxfingerprint.default.so:$(TARGET_COPY_OUT_VENDOR)/lib64/hw/gxfingerprint.default.so \
    vendor/gree/g0345d/proprietary/vendor/lib64/binder_bridge.so:$(TARGET_COPY_OUT_VENDOR)/lib64/binder_bridge.so \
    vendor/gree/g0345d/proprietary/vendor/lib64/libQSEEComAPI.so:$(TARGET_COPY_OUT_VENDOR)/lib64/libQSEEComAPI.so \
    vendor/gree/g0345d/proprietary/vendor/lib64/libfpservice.so:$(TARGET_COPY_OUT_VENDOR)/lib64/libfpservice.so \
    vendor/gree/g0345d/proprietary/vendor/lib64/libfp_client.so:$(TARGET_COPY_OUT_VENDOR)/lib64/libfp_client.so \
    vendor/gree/g0345d/proprietary/vendor/lib64/libfpnav.so:$(TARGET_COPY_OUT_VENDOR)/lib64/libfpnav.so \
    vendor/gree/g0345d/proprietary/vendor/lib64/libshim_binder.so:$(TARGET_COPY_OUT_VENDOR)/lib64/libshim_binder.so \
    vendor/gree/g0345d/proprietary/vendor/lib64/libstdc++_vendor.so:$(TARGET_COPY_OUT_VENDOR)/lib64/libstdc++_vendor.so \
    vendor/gree/g0345d/proprietary/vendor/lib64/libdrmfs.so:$(TARGET_COPY_OUT_VENDOR)/lib64/libdrmfs.so \
    vendor/gree/g0345d/proprietary/vendor/lib64/libdrmtime.so:$(TARGET_COPY_OUT_VENDOR)/lib64/libdrmtime.so \
    vendor/gree/g0345d/proprietary/vendor/lib64/libssd.so:$(TARGET_COPY_OUT_VENDOR)/lib64/libssd.so \
    vendor/gree/g0345d/proprietary/vendor/lib64/libqisl.so:$(TARGET_COPY_OUT_VENDOR)/lib64/libqisl.so \
    vendor/gree/g0345d/proprietary/vendor/lib64/libGPreqcancel.so:$(TARGET_COPY_OUT_VENDOR)/lib64/libGPreqcancel.so \
    vendor/gree/g0345d/proprietary/vendor/lib64/libGPreqcancel_svc.so:$(TARGET_COPY_OUT_VENDOR)/lib64/libGPreqcancel_svc.so \
    vendor/gree/g0345d/proprietary/vendor/lib64/libdiag.so:$(TARGET_COPY_OUT_VENDOR)/lib64/libdiag.so \
    vendor/gree/g0345d/proprietary/vendor/lib64/libtime_genoff.so:$(TARGET_COPY_OUT_VENDOR)/lib64/libtime_genoff.so
