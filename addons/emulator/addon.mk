ifeq ($(EMULATORON),1)
FKPT2_ADDON_SOURCES += addons/emulator/emulator.c addons/emulator/emulator_registry.c
FKPT2_ADDON_DESCRIPTORS += fkpt2_emulator_addon
endif
