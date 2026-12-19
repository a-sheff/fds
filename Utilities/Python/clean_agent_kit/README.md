# Unified Clean-Agent, Inert-Gas, Aerosol & Water-Mist FDS Toolkit (`clean_agent_kit`)

Engineering design and FDS post-processing package for Prototype 5 (`Source/fire.f90` `EXTINCT_2` catalytic radical-inhibition & scalar-dissipation strain extinction).

## Supported Extinguishing Systems & Standards
- **NFPA 2001 / ISO 14520**: `IG-100` (`N2`), `IG-01` (`Ar`), `IG-541` (`52% N2 / 40% Ar / 8% CO2`), `HFC-227ea` (`C3HF7`), and `FK-5-1-12` (`Novec 1230`, `C6F12O` flashing two-phase liquid droplets).
- **NFPA 12**: `CO2` total-flooding blowdown (`60 s`).
- **NFPA 2010**: Condensed potassium radical-scavenging aerosol (`K2CO3_AEROSOL`, `10 s` generator discharge).
- **NFPA 750**: Bimodal fine water mist (`45 µm` evaporating flame-entrained mode + `160 µm` high-momentum plume-penetrating mode).
- **FSSA PRG-01 / FIA**: Dual-acting (positive displacement overpressure + flashing-liquid evaporative vacuum) `&ZONE` + `&HVAC` pressure-relief damper sizing.

## CLI Usage
```bash
python -m clean_agent_kit.clean_agent_designer generate \
    --agent FK-5-1-12 --volume 36.0 --structural-limit 250.0 -o fk5112_block.fds
```
