# G0345D vendor package (mainline bring-up).
PRODUCT_SOONG_NAMESPACES += vendor/gree/g0345d

# NXP PN548 NCI HAL from stock G0345D.  The generic HIDL 1.0 NFC service
# loads /vendor/lib64/hw/nfc_nci.gree.default.so through ro.hardware.nfc_nci.
PRODUCT_PACKAGES += \
    nfc_nci.gree.default

PRODUCT_COPY_FILES += \
    vendor/gree/g0345d/proprietary/vendor/firmware/libpn548ad_fw.so:$(TARGET_COPY_OUT_VENDOR)/firmware/libpn548ad_fw.so

# Goodix fingerprint TEE application (extracted from stock G0345D system.img).
PRODUCT_COPY_FILES += \
    vendor/gree/g0345d/proprietary/vendor/etc/firmware/goodixfp.b00:$(TARGET_COPY_OUT_VENDOR)/etc/firmware/goodixfp.b00 \
    vendor/gree/g0345d/proprietary/vendor/etc/firmware/goodixfp.b01:$(TARGET_COPY_OUT_VENDOR)/etc/firmware/goodixfp.b01 \
    vendor/gree/g0345d/proprietary/vendor/etc/firmware/goodixfp.b02:$(TARGET_COPY_OUT_VENDOR)/etc/firmware/goodixfp.b02 \
    vendor/gree/g0345d/proprietary/vendor/etc/firmware/goodixfp.b03:$(TARGET_COPY_OUT_VENDOR)/etc/firmware/goodixfp.b03 \
    vendor/gree/g0345d/proprietary/vendor/etc/firmware/goodixfp.b04:$(TARGET_COPY_OUT_VENDOR)/etc/firmware/goodixfp.b04 \
    vendor/gree/g0345d/proprietary/vendor/etc/firmware/goodixfp.b05:$(TARGET_COPY_OUT_VENDOR)/etc/firmware/goodixfp.b05 \
    vendor/gree/g0345d/proprietary/vendor/etc/firmware/goodixfp.b06:$(TARGET_COPY_OUT_VENDOR)/etc/firmware/goodixfp.b06 \
    vendor/gree/g0345d/proprietary/vendor/etc/firmware/goodixfp.flist:$(TARGET_COPY_OUT_VENDOR)/etc/firmware/goodixfp.flist \
    vendor/gree/g0345d/proprietary/vendor/etc/firmware/goodixfp.mdt:$(TARGET_COPY_OUT_VENDOR)/etc/firmware/goodixfp.mdt

# Goodix fingerprint / QSEECom prebuilt modules (see Android.bp).
PRODUCT_PACKAGES += \
    g0345d_bin_qseecomd \
    g0345d_bin_gx_fpd \
    g0345d_bin_gx_fp_authd \
    g0345d_lib_fingerprint_qcom_so \
    g0345d_lib_gxfingerprint_default_so \
    g0345d_lib_binder_bridge_so \
    g0345d_lib_libQSEEComAPI_so \
    g0345d_lib_libfpservice_so \
    g0345d_lib_libfp_client_so \
    g0345d_lib_libfpnav_so \
    g0345d_lib_libshim_binder_so \
    g0345d_lib_libdrmfs_so \
    g0345d_lib_libdrmtime_so \
    g0345d_lib_libssd_so \
    g0345d_lib_libqisl_so \
    g0345d_lib_libGPreqcancel_so \
    g0345d_lib_libGPreqcancel_svc_so \
    g0345d_lib_libdiag_so \
    g0345d_lib_libtime_genoff_so \
    libstdc++_vendor
