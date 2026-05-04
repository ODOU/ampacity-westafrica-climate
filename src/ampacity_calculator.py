"""
Steady-state ampacity calculator for overhead transmission conductors.

Implements the conductor thermal-balance equation P_J + P_S = P_C + P_R,
solved for the maximum allowable current at a given conductor temperature
(default: 100 deg C continuous rating per IEEE Std 738).

Cooling-method options (CoolingMethod enum):
  - BARTOS:    Churchill-Bernstein convective correlation, default;
               follows Bartos et al. (2016, Environ. Res. Lett.)
  - MCADAMS_1: IEEE 738 forced-convection option 1
  - MCADAMS_2: IEEE 738 forced-convection option 2
  - NATURAL:   natural convection (no wind)

Conductor specification: ConductorProperties dataclass — outer diameter,
DC resistance at 20 deg C, temperature coefficient of resistance,
solar absorptivity, surface emissivity.

Default conductor: BISON ACSR 382-AL1/49-ST1A (D=27.00 mm, R20=0.0758 Ohm/km).

Reference:
  Bartos, M., et al. (2016). Impacts of rising air temperatures on electric
  transmission ampacity and peak electricity load in the United States.
  Environmental Research Letters, 11(11), 114008.
"""
import math
from dataclasses import dataclass
from enum import Enum

class CoolingMethod(Enum):
    """Enumeration of available convective cooling calculation methods"""
    MCADAMS_1 = "mcadams_1"      # IEEE Option 1
    MCADAMS_2 = "mcadams_2"      # IEEE Option 2
    NATURAL = "natural"          # Natural convection
    BARTOS = "bartos"           # Bartos et al. method (default)

@dataclass
class ConductorProperties:
    """Class to store conductor physical and electrical properties"""
    name: str
    diameter: float          # meters
    r20: float              # DC resistance at 20°C (ohm/m)
    alpha20: float          # Temperature coefficient (/°C)
    steel_core_diameter: float  # meters
    emissivity: float       # Surface emissivity
    absorptivity: float     # Solar absorptivity
    ac_dc_ratio: float      # AC/DC resistance ratio

@dataclass
class EnvironmentalConditions:
    """Class to store environmental conditions"""
    ambient_temp: float     # °C
    solar_radiation: float  # W/m²
    wind_speed: float       # m/s
    elevation: float = 0    # meters
    wind_angle: float = 90  # degrees
    frequency: float = 50   # Hz

class AmpacityCalculator:
    """Calculate ampacity of overhead conductors using various methods"""
    
    STEFAN_BOLTZMANN = 5.67e-8  # Stefan-Boltzmann constant W/m²K⁴

    def __init__(self, conductor: ConductorProperties):
        self.conductor = conductor

    def _calculate_dc_resistance(self, temp: float) -> float:
        """Calculate temperature-corrected DC resistance"""
        return self.conductor.r20 * (1 + self.conductor.alpha20 * (temp - 20))

    def _calculate_ac_resistance(self, temp: float) -> float:
        """Calculate AC resistance using CIGRE correction factor"""
        return self.conductor.ac_dc_ratio * self._calculate_dc_resistance(temp)

    def _calculate_air_properties(self, t_film: float, elevation: float):
        """Calculate air properties at film temperature"""
        # Air density
        rho = (1.293 - 1.525e-4 * elevation + 6.379e-9 * elevation) / (1 + 0.00367 * t_film)
        
        # Dynamic viscosity (McAdams method)
        mu_mcadams = (1.458e-6 * (t_film + 273)**1.5) / (t_film + 383.4)
        
        # Dynamic viscosity (Bartos method)
        mu_bartos = (17.239 + 4.635e-2 * t_film - 2.03e-5 * t_film**2) * 1e-6
        
        # Thermal conductivity
        lambda_f = 2.424e-2 + 7.477e-5 * t_film - 4.407e-9 * t_film**2
        
        # Thermal conductivity for bartos
        lambda_bartos = 2.42e-2 + t_film * 7.2e-5
        
        # Kinematic viscosity
        v_f = 1.32e-5 + t_film * 9.5e-8
        
        # Prandtl number
        pr = 0.715 - 2.5e-4 * t_film
        
        return {
            'rho': rho,
            'mu_mcadams': mu_mcadams,
            'mu_bartos': mu_bartos,
            'lambda_f': lambda_f,
            'lambda_bartos': lambda_bartos,
            'v_f': v_f,
            'pr': pr
        }

    def _calculate_radiative_cooling(self, conductor_temp: float, ambient_temp: float) -> float:
        """Calculate radiative heat loss rate"""
        Ts_K = conductor_temp + 273
        Ta_K = ambient_temp + 273
        return (math.pi * self.conductor.diameter * self.STEFAN_BOLTZMANN * 
                self.conductor.emissivity * (Ts_K**4 - Ta_K**4))

    def _calculate_solar_heating(self, solar_radiation: float) -> float:
        """Calculate solar heat gain"""
        return self.conductor.absorptivity * solar_radiation * self.conductor.diameter

    def _calculate_convective_cooling_mcadams1(self, conductor_temp: float, ambient_temp: float, 
                                             wind_speed: float, air_props: dict, wind_angle: float) -> float:
        """Calculate convective cooling using McAdams method 1"""
        k_angle = 1.194 - math.cos(math.radians(wind_angle))
        reynolds = wind_speed * air_props['rho'] * self.conductor.diameter / air_props['mu_mcadams']
        return k_angle * (1.01 + 1.35 * reynolds**0.52) * air_props['lambda_f'] * (conductor_temp - ambient_temp)

    def _calculate_convective_cooling_mcadams2(self, conductor_temp: float, ambient_temp: float, 
                                             wind_speed: float, air_props: dict, wind_angle: float) -> float:
        """Calculate convective cooling using McAdams method 2"""
        k_angle = 1.194 - math.cos(math.radians(wind_angle))
        reynolds = wind_speed * air_props['rho'] * self.conductor.diameter / air_props['mu_mcadams']
        return k_angle * 0.754 * reynolds**0.6 * air_props['lambda_f'] * (conductor_temp - ambient_temp)

    def _calculate_natural_convection(self, conductor_temp: float, ambient_temp: float, 
                                    air_props: dict) -> float:
        """Calculate natural convective cooling"""
        return (3.645 * air_props['rho']**0.5 * self.conductor.diameter**0.75 * 
                (conductor_temp - ambient_temp)**1.25)

    def _calculate_convective_cooling_bartos(self, conductor_temp: float, ambient_temp: float, 
                                           wind_speed: float, air_props: dict, wind_angle: float) -> float:
        """Calculate convective cooling using Bartos method"""
        reynolds = (self.conductor.diameter * wind_speed * air_props['rho']) / air_props['mu_bartos']
        
        a = 0.62 * (reynolds**0.5) * (air_props['pr']**(1/3))
        b = (1 + (0.4/air_props['pr'])**(2/3))**0.25
        c = (1 + (reynolds/282000)**(5/8))**0.8
        h = 0.3 + (a/b) * c * (air_props['lambda_bartos']/self.conductor.diameter)
        
        return math.pi * (conductor_temp - ambient_temp) * h * self.conductor.diameter

    def calculate_convective_cooling(self, conductor_temp: float, conditions: EnvironmentalConditions, 
                                   method: CoolingMethod = CoolingMethod.BARTOS) -> float:
        """Calculate convective cooling using specified method"""
        t_film = (conductor_temp + conditions.ambient_temp) / 2
        air_props = self._calculate_air_properties(t_film, conditions.elevation)
        
        cooling_methods = {
            CoolingMethod.MCADAMS_1: self._calculate_convective_cooling_mcadams1,
            CoolingMethod.MCADAMS_2: self._calculate_convective_cooling_mcadams2,
            CoolingMethod.NATURAL: self._calculate_natural_convection,
            CoolingMethod.BARTOS: self._calculate_convective_cooling_bartos
        }
        
        if method == CoolingMethod.NATURAL:
            return cooling_methods[method](conductor_temp, conditions.ambient_temp, air_props)
        else:
            return cooling_methods[method](conductor_temp, conditions.ambient_temp, 
                                         conditions.wind_speed, air_props, conditions.wind_angle)

    def calculate_ampacity(self, conditions: EnvironmentalConditions, max_temp: float = 75,
                          cooling_method: CoolingMethod = CoolingMethod.BARTOS) -> float:
        """
        Calculate conductor ampacity based on thermal balance
        
        Args:
            conditions: Environmental conditions
            max_temp: Maximum allowable conductor temperature (°C)
            cooling_method: Method to use for convective cooling calculation
            
        Returns:
            float: Maximum allowable current (amperes)
        """
        # Calculate heat balance components
        q_r = self._calculate_radiative_cooling(max_temp, conditions.ambient_temp)
        q_c = self.calculate_convective_cooling(max_temp, conditions, cooling_method)
        q_s = self._calculate_solar_heating(conditions.solar_radiation)
        
        # Calculate AC resistance at maximum temperature
        r_ac = self._calculate_ac_resistance(max_temp)
        
        return math.sqrt((q_r + q_c - q_s) / r_ac)

if __name__ == "__main__":
    # Example usage
    bison = ConductorProperties(
        name="BISON",
        diameter=27.00e-3,          # 27.00 mm
        r20=0.0758e-3,             # 0.0758 ohm/km converted to ohm/m
        alpha20=0.00403,           # Temperature coefficient
        steel_core_diameter=9e-3,   # 3*3 mm
        emissivity=0.8,
        absorptivity=0.8,
        ac_dc_ratio=1.0123
    )
    
    conditions = EnvironmentalConditions(
        ambient_temp=40,        # °C
        solar_radiation=1210,   # W/m²
        wind_speed=0.61,        # m/s
    )
    
    calculator = AmpacityCalculator(bison)
    ampacity = calculator.calculate_ampacity(conditions, max_temp=100)
    print(f"Calculated ampacity: {ampacity:.2f} A")

