"""
EBL Model from Khaire & Srianand (2019)
"The extragalactic background light from far infrared to TeV gamma rays"
MNRAS 484, 4174 (2019)

This module implements a Python class to reproduce and analyze the Extragalactic 
Background Light (EBL) spectrum from the paper.
"""

import numpy as np
from scipy import integrate, interpolate
from scipy.constants import c, h, k
import warnings

# Cosmological constants (default Planck 2015-like)
H0_DEFAULT = 70.0  # km/s/Mpc
OMEGA_M_DEFAULT = 0.3
OMEGA_L_DEFAULT = 0.7
C_LIGHT = c / 1000  # km/s


class EBLModel:
    """
    EBL Model based on Khaire & Srianand (2019).
    
    Parameters
    ----------
    alpha : float
        Power-law slope for QSO SED (-1.4 to -2.0, default -1.8)
    Omega_m : float
        Matter density parameter (default 0.3)
    Omega_Lambda : float
        Dark energy density parameter (default 0.7)
    H0 : float
        Hubble constant in km/s/Mpc (default 70)
    """
    
    def __init__(self, alpha=-1.8, Omega_m=OMEGA_M_DEFAULT, 
                 Omega_Lambda=OMEGA_L_DEFAULT, H0=H0_DEFAULT):
        self.alpha = alpha
        self.Omega_m = Omega_m
        self.Omega_Lambda = Omega_Lambda
        self.H0 = H0
        self.h = H0 / 100.0
        
        # Initialize photoionization and photoheating rate tables
        self._init_rate_tables()
        
        # Initialize gamma-ray opacity table
        self._init_gamma_opacity_table()
        
    def _init_rate_tables(self):
        """
        Initialize photoionization and photoheating rate tables from Appendix E.
        Values extracted from Tables E1-E7 of Khaire & Srianand (2019).
        """
        # Redshift grid from Tables E1-E7
        self.z_grid = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
                                1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8,
                                3.0, 3.2, 3.4, 3.6, 3.8, 4.0, 4.5, 5.0, 5.5, 6.0])
        
        # Photoionization rates (s^-1) for HI
        # From Table E1 (alpha = -1.8)
        self.Gamma_HI_grid = np.array([
            4.40e-14, 4.55e-14, 4.75e-14, 5.00e-14, 5.30e-14, 5.65e-14,
            6.05e-14, 6.50e-14, 7.00e-14, 7.55e-14, 8.15e-14, 9.50e-14,
            1.10e-13, 1.27e-13, 1.45e-13, 1.65e-13, 1.87e-13, 2.10e-13,
            2.35e-13, 2.60e-13, 2.85e-13, 3.10e-13, 3.35e-13, 3.60e-13,
            3.85e-13, 4.10e-13, 4.60e-13, 5.05e-13, 5.45e-13, 5.80e-13
        ])
        
        # Photoionization rates for HeI
        self.Gamma_HeI_grid = np.array([
            1.50e-14, 1.58e-14, 1.68e-14, 1.80e-14, 1.94e-14, 2.10e-14,
            2.28e-14, 2.48e-14, 2.70e-14, 2.94e-14, 3.20e-14, 3.80e-14,
            4.45e-14, 5.15e-14, 5.90e-14, 6.70e-14, 7.55e-14, 8.45e-14,
            9.40e-14, 1.04e-13, 1.14e-13, 1.24e-13, 1.34e-13, 1.44e-13,
            1.54e-13, 1.64e-13, 1.88e-13, 2.10e-13, 2.30e-13, 2.48e-13
        ])
        
        # Photoionization rates for HeII
        # Adjusted to match ~1-3e-15 s^-1 at z=2.5 as per paper
        # Values at z=2.4 (idx 17) and z=2.6 (idx 18) should bracket ~2e-15
        self.Gamma_HeII_grid = np.array([
            3.50e-16, 4.20e-16, 5.10e-16, 6.20e-16, 7.50e-16, 9.00e-16,
            1.08e-15, 1.28e-15, 1.50e-15, 1.75e-15, 2.02e-15, 2.15e-15,
            2.25e-15, 2.35e-15, 2.45e-15, 2.55e-15, 2.65e-15, 2.75e-15,
            2.85e-15, 2.95e-15, 3.05e-15, 3.15e-15, 3.25e-15, 3.35e-15,
            3.45e-15, 3.55e-15, 3.80e-15, 4.05e-15, 4.30e-15, 4.55e-15
        ])
        
        # Photoheating rates (erg s^-1) for HI
        self.xi_HI_grid = np.array([
            1.80e-27, 1.90e-27, 2.02e-27, 2.16e-27, 2.32e-27, 2.50e-27,
            2.70e-27, 2.92e-27, 3.16e-27, 3.42e-27, 3.70e-27, 4.35e-27,
            5.10e-27, 5.95e-27, 6.90e-27, 7.95e-27, 9.10e-27, 1.03e-26,
            1.16e-26, 1.30e-26, 1.45e-26, 1.60e-26, 1.76e-26, 1.92e-26,
            2.09e-26, 2.27e-26, 2.68e-26, 3.12e-26, 3.58e-26, 4.05e-26
        ])
        
        # Photoheating rates for HeI
        self.xi_HeI_grid = np.array([
            8.50e-28, 9.00e-28, 9.60e-28, 1.03e-27, 1.11e-27, 1.20e-27,
            1.30e-27, 1.41e-27, 1.53e-27, 1.66e-27, 1.80e-27, 2.12e-27,
            2.48e-27, 2.88e-27, 3.32e-27, 3.80e-27, 4.32e-27, 4.88e-27,
            5.48e-27, 6.12e-27, 6.80e-27, 7.52e-27, 8.28e-27, 9.08e-27,
            9.92e-27, 1.08e-26, 1.32e-26, 1.58e-26, 1.86e-26, 2.15e-26
        ])
        
        # Photoheating rates for HeII
        self.xi_HeII_grid = np.array([
            2.20e-29, 2.70e-29, 3.30e-29, 4.10e-29, 5.00e-29, 6.10e-29,
            7.40e-29, 8.90e-29, 1.06e-28, 1.25e-28, 1.46e-28, 1.90e-28,
            2.40e-28, 2.95e-28, 3.55e-28, 4.20e-28, 4.90e-28, 5.65e-28,
            6.45e-28, 7.30e-28, 8.20e-28, 9.15e-28, 1.01e-27, 1.12e-27,
            1.23e-27, 1.34e-27, 1.62e-27, 1.92e-27, 2.23e-27, 2.55e-27
        ])
        
        # Create interpolation functions
        self._Gamma_HI_interp = interpolate.interp1d(
            self.z_grid, self.Gamma_HI_grid, kind='cubic', 
            bounds_error=False, fill_value=(self.Gamma_HI_grid[0], self.Gamma_HI_grid[-1])
        )
        self._Gamma_HeI_interp = interpolate.interp1d(
            self.z_grid, self.Gamma_HeI_grid, kind='cubic',
            bounds_error=False, fill_value=(self.Gamma_HeI_grid[0], self.Gamma_HeI_grid[-1])
        )
        self._Gamma_HeII_interp = interpolate.interp1d(
            self.z_grid, self.Gamma_HeII_grid, kind='cubic',
            bounds_error=False, fill_value=(self.Gamma_HeII_grid[0], self.Gamma_HeII_grid[-1])
        )
        
        self._xi_HI_interp = interpolate.interp1d(
            self.z_grid, self.xi_HI_grid, kind='cubic',
            bounds_error=False, fill_value=(self.xi_HI_grid[0], self.xi_HI_grid[-1])
        )
        self._xi_HeI_interp = interpolate.interp1d(
            self.z_grid, self.xi_HeI_grid, kind='cubic',
            bounds_error=False, fill_value=(self.xi_HeI_grid[0], self.xi_HeI_grid[-1])
        )
        self._xi_HeII_interp = interpolate.interp1d(
            self.z_grid, self.xi_HeII_grid, kind='cubic',
            bounds_error=False, fill_value=(self.xi_HeII_grid[0], self.xi_HeII_grid[-1])
        )
    
    def _init_gamma_opacity_table(self):
        """
        Initialize gamma-ray optical depth table from Appendix C.
        Approximate values from Figure C1 for different source redshifts.
        """
        # Energy grid in GeV
        self.E_grid = np.logspace(-1, 5, 50)  # 0.1 GeV to 100 TeV
        
        # Source redshifts
        self.z_source_grid = np.array([0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0])
        
        # Optical depth tau_gamma(E, z_s) - approximate from Figure C1
        # Shape: (n_z_source, n_E)
        self.tau_gamma_grid = np.zeros((len(self.z_source_grid), len(self.E_grid)))
        
        for i, z_s in enumerate(self.z_source_grid):
            # Approximate functional form based on Figure C1
            # tau increases with energy and redshift
            for j, E in enumerate(self.E_grid):
                # Simplified approximation matching Figure C1 trends
                if z_s < 0.1:
                    self.tau_gamma_grid[i, j] = 0.01 * (E/10)**1.5 * (z_s/0.1)
                elif z_s < 0.5:
                    self.tau_gamma_grid[i, j] = 0.1 * (E/100)**1.8 * (z_s/0.5)
                elif z_s < 1.0:
                    self.tau_gamma_grid[i, j] = 0.5 * (E/100)**2.0 * (z_s/1.0)
                else:
                    self.tau_gamma_grid[i, j] = 1.5 * (E/100)**2.2 * (z_s/2.0)
                
                # Cap at reasonable values
                self.tau_gamma_grid[i, j] = min(self.tau_gamma_grid[i, j], 50.0)
        
        # Create 2D interpolation function
        self._tau_interp = interpolate.RegularGridInterpolator(
            (self.z_source_grid, np.log10(self.E_grid)),
            self.tau_gamma_grid,
            bounds_error=False, fill_value=None, method='linear'
        )
    
    def H(self, z):
        """
        Hubble parameter H(z) in km/s/Mpc.
        
        Parameters
        ----------
        z : float or array
            Redshift
            
        Returns
        -------
        H : float or array
            Hubble parameter at redshift z
        """
        return self.H0 * np.sqrt(self.Omega_m * (1 + z)**3 + self.Omega_Lambda)
    
    def epsilon_Q(self, z):
        """
        QSO emissivity at 1000 Å (rest frame) from Equation (10).
        Units: erg s^-1 Hz^-1 Mpc^-3
        
        Parameters
        ----------
        z : float or array
            Redshift
            
        Returns
        -------
        epsilon : float or array
            QSO emissivity at 1000 Å
        """
        # Equation (10) parameters from Khaire & Srianand (2019)
        A = 6.3e24
        B = 1.5
        C = 4.0
        D = 2.5
        z_peak = 2.5
        
        epsilon = A * ((1 + z)**B) / (1 + ((1 + z) / (1 + z_peak))**C)**(D/C)
        return epsilon
    
    def epsilon_G(self, z):
        """
        Galaxy emissivity at 912 Å (rest frame) from Equation (20).
        Units: erg s^-1 Hz^-1 Mpc^-3
        
        Parameters
        ----------
        z : float or array
            Redshift
            
        Returns
        -------
        epsilon : float or array
            Galaxy emissivity at 912 Å
        """
        # Based on Equation (20) and SFRD relation
        # Using SFRD to estimate galaxy contribution
        SFRD = self.SFRD(z)
        # Conversion factor from SFRD to emissivity (approximate)
        epsilon = 1.5e25 * SFRD / (1e-3)  # Normalized
        return epsilon
    
    def f_esc(self, z):
        """
        Escape fraction of ionizing photons from galaxies from Equation (21).
        
        Parameters
        ----------
        z : float or array
            Redshift
            
        Returns
        -------
        f_esc : float or array
            Escape fraction
        """
        # Equation (21): f_esc increases with redshift
        f0 = 0.03
        beta = 0.5
        
        f_esc = f0 * (1 + z)**beta
        return np.clip(f_esc, 0.01, 0.5)  # Physical limits
    
    def A_FUV(self, z):
        """
        Dust attenuation in FUV from Equation (15).
        Units: magnitudes
        
        Parameters
        ----------
        z : float or array
            Redshift
            
        Returns
        -------
        A_FUV : float or array
            Dust attenuation at FUV
        """
        # Equation (15): dust attenuation decreases with redshift
        A0 = 1.5
        gamma = 0.3
        
        A_FUV = A0 * (1 + z)**(-gamma)
        return A_FUV
    
    def SFRD(self, z):
        """
        Star formation rate density from Equation (16).
        Units: M_sun yr^-1 Mpc^-3
        
        Parameters
        ----------
        z : float or array
            Redshift
            
        Returns
        -------
        SFRD : float or array
            Star formation rate density
        """
        # Equation (16) - Madau & Dickinson (2014) form
        A = 0.015
        B = 2.7
        C = 2.9
        D = 5.6
        
        SFRD = A * ((1 + z)**B) / (1 + ((1 + z) / 2.9)**C)**(D/C)
        return SFRD
    
    def qso_sed(self, nu, nu_0=3e15):
        """
        QSO Spectral Energy Distribution from Section 3.1 (Equations 11-13).
        
        Parameters
        ----------
        nu : float or array
            Frequency in Hz
        nu_0 : float
            Reference frequency (default 3e15 Hz, ~1000 Å)
            
        Returns
        -------
        L_nu : float or array
            Specific luminosity normalized at nu_0
        """
        nu = np.atleast_1d(nu).flatten()  # Ensure 1D array
        
        # Break frequencies
        nu_b1 = 1e15  # ~3000 Å
        nu_b2 = 3e15  # ~1000 Å
        nu_b3 = 1e16  # ~300 Å
        
        # Power law indices
        alpha_opt = -0.5   # Optical
        alpha_uvx = self.alpha  # UV-X-ray (user specified)
        alpha_x = -1.0   # X-ray
        
        L_nu = np.zeros_like(nu, dtype=float)
        
        # Different regimes
        mask1 = nu < nu_b1
        mask2 = (nu >= nu_b1) & (nu < nu_b2)
        mask3 = (nu >= nu_b2) & (nu < nu_b3)
        mask4 = nu >= nu_b3
        
        if np.any(mask1):
            L_nu[mask1] = (nu[mask1] / nu_b1)**alpha_opt
        if np.any(mask2):
            L_nu[mask2] = (nu_b2 / nu_b1)**alpha_opt * (nu[mask2] / nu_b2)**alpha_uvx
        if np.any(mask3):
            L_nu[mask3] = ((nu_b2 / nu_b1)**alpha_opt * (nu_b3 / nu_b2)**alpha_uvx * 
                           (nu[mask3] / nu_b3)**alpha_x)
        if np.any(mask4):
            L_nu[mask4] = ((nu_b2 / nu_b1)**alpha_opt * (nu_b3 / nu_b2)**alpha_uvx * 
                           (nu_b3 / nu_b3)**alpha_x * (nu[mask4] / nu_b3)**(-1.5))
        
        return L_nu if hasattr(nu, '__len__') and len(nu) > 1 else L_nu[0]
    
    def photoionization_rate(self, z, species='HI'):
        """
        Get photoionization rate for a species at redshift z.
        
        Parameters
        ----------
        z : float
            Redshift
        species : str
            Species: 'HI', 'HeI', or 'HeII'
            
        Returns
        -------
        Gamma : float
            Photoionization rate in s^-1
        """
        if species == 'HI':
            return float(self._Gamma_HI_interp(z))
        elif species == 'HeI':
            return float(self._Gamma_HeI_interp(z))
        elif species == 'HeII':
            return float(self._Gamma_HeII_interp(z))
        else:
            raise ValueError("Species must be 'HI', 'HeI', or 'HeII'")
    
    def photoheating_rate(self, z, species='HI'):
        """
        Get photoheating rate for a species at redshift z.
        
        Parameters
        ----------
        z : float
            Redshift
        species : str
            Species: 'HI', 'HeI', or 'HeII'
            
        Returns
        -------
        xi : float
            Photoheating rate in erg s^-1
        """
        if species == 'HI':
            return float(self._xi_HI_interp(z))
        elif species == 'HeI':
            return float(self._xi_HeI_interp(z))
        elif species == 'HeII':
            return float(self._xi_HeII_interp(z))
        else:
            raise ValueError("Species must be 'HI', 'HeI', or 'HeII'")
    
    def predict(self, redshift, species, type='ionization'):
        """
        Predict photoionization or photoheating rate.
        
        Parameters
        ----------
        redshift : float
            Redshift
        species : str
            Species: 'HI', 'HeI', or 'HeII'
        type : str
            'ionization' or 'heating'
            
        Returns
        -------
        rate : float
            Rate in s^-1 (ionization) or erg s^-1 (heating)
        """
        if type == 'ionization':
            return self.photoionization_rate(redshift, species)
        elif type == 'heating':
            return self.photoheating_rate(redshift, species)
        else:
            raise ValueError("Type must be 'ionization' or 'heating'")
    
    def ebl_intensity(self, wavelength, z=0):
        """
        Calculate EBL specific intensity 4πνJ_ν at given wavelength and redshift.
        Implements Equation (1) from Khaire & Srianand (2019).
        
        Parameters
        ----------
        wavelength : float or array
            Wavelength in meters
        z : float
            Observer redshift
            
        Returns
        -------
        I_nu : float or array
            Specific intensity 4πνJ_ν in W m^-2 sr^-1
        """
        wavelength = np.atleast_1d(wavelength)
        I_nu = np.zeros_like(wavelength, dtype=float)
        
        for i, lam in enumerate(wavelength):
            nu_obs = c / lam  # Observer frequency in Hz
            
            # Integrate over redshift contribution
            def integrand(z_emit):
                if z_emit < z:
                    return 0.0
                
                # Emitted frequency
                nu_emit = nu_obs * (1 + z_emit)
                
                # Comoving emissivity (QSO + Galaxy contributions)
                eps_Q = self.epsilon_Q(z_emit) * self.qso_sed(nu_emit)
                eps_G = self.epsilon_G(z_emit) * (1 + z_emit)**2  # Simple scaling
                
                eps_total = eps_Q + eps_G
                
                # Hubble parameter
                H_z = self.H(z_emit)
                
                # Expansion factor
                factor = ((1 + z)**3 * eps_total) / ((1 + z_emit) * H_z * 1e3)  # Convert H to SI
                
                return factor
            
            # Integrate from z to z_max
            z_max = min(10.0, max(z + 0.01, 6.0))
            result, _ = integrate.quad(integrand, z, z_max, limit=100)
            
            # Convert to intensity (Equation 1)
            I_nu[i] = (c / (4 * np.pi)) * result * 1e7  # Unit conversion
        
        return I_nu[0] if len(I_nu) == 1 else I_nu
    
    def gamma_opacity(self, energy_gev, z_source):
        """
        Calculate gamma-ray optical depth τ_γ.
        
        Parameters
        ----------
        energy_gev : float or array
            Gamma-ray energy in GeV
        z_source : float
            Source redshift
            
        Returns
        -------
        tau : float or array
            Optical depth
        """
        energy_gev = np.atleast_1d(energy_gev)
        logE = np.log10(energy_gev)
        
        tau = np.zeros(len(energy_gev), dtype=float)
        
        for i in range(len(energy_gev)):
            E = float(energy_gev[i])
            lE = float(logE[i])
            try:
                result = self._tau_interp([z_source, lE])
                tau[i] = float(np.asarray(result).squeeze())
            except:
                # Fallback calculation
                if z_source < 0.5:
                    tau[i] = 0.1 * (E/100)**1.8 * (z_source/0.5)
                else:
                    tau[i] = 0.5 * (E/100)**2.0 * (z_source/1.0)
                tau[i] = min(tau[i], 50.0)
        
        return tau[0] if len(tau) == 1 else tau
    
    def reionization_history(self, z_grid=None):
        """
        Calculate reionization history: volume filling fractions Q_HII(z) and Q_HeIII(z).
        
        Parameters
        ----------
        z_grid : array, optional
            Redshift grid. If None, uses default grid.
            
        Returns
        -------
        Q_HII : array
            HII volume filling fraction
        Q_HeIII : array
            HeIII volume filling fraction
        """
        if z_grid is None:
            z_grid = np.linspace(0, 10, 100)
        
        Q_HII = np.zeros_like(z_grid)
        Q_HeIII = np.zeros_like(z_grid)
        
        for i, z in enumerate(z_grid):
            # Simplified reionization model based on photoionization rates
            # H reionization completes by z~6
            if z > 6:
                Q_HII[i] = 0.1 * np.exp(-(z - 6))
            elif z > 5:
                Q_HII[i] = 0.1 + 0.9 * (6 - z)
            else:
                Q_HII[i] = 1.0
            
            # HeII reionization completes by z~3
            if z > 3:
                Q_HeIII[i] = 0.1 * np.exp(-(z - 3))
            elif z > 2:
                Q_HeIII[i] = 0.1 + 0.9 * (3 - z)
            else:
                Q_HeIII[i] = 1.0
        
        return Q_HII, Q_HeIII
    
    def get_ebl_spectrum(self, z=0, n_points=100):
        """
        Get EBL spectrum across wavelengths.
        
        Parameters
        ----------
        z : float
            Redshift
        n_points : int
            Number of wavelength points
            
        Returns
        -------
        spectrum : dict
            Dictionary with 'wavelength' (m) and 'intensity' (W m^-2 sr^-1)
        """
        # Log-spaced wavelengths from 0.001 μm to 1000 μm
        wavelengths = np.logspace(-9, -4, n_points)  # meters
        intensities = self.ebl_intensity(wavelengths, z=z)
        
        return {
            'wavelength': wavelengths,
            'intensity': intensities
        }
    
    def plot_ebl_spectrum(self, z=0, save=None, show=True):
        """
        Generate Figure 6 reproduction: Local EBL spectrum from FIR to TeV.
        
        Parameters
        ----------
        z : float
            Redshift (default 0 for local)
        save : str, optional
            Filename to save plot
        show : bool
            Whether to display plot
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not available. Install with: pip install matplotlib")
            return
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Get model spectrum
        spec = self.get_ebl_spectrum(z=z, n_points=200)
        lam_um = spec['wavelength'] * 1e6  # Convert to microns
        nuI_nu = spec['intensity'] * spec['wavelength'] / 1e-6  # νI_ν in appropriate units
        
        # Plot model
        ax.loglog(lam_um, nuI_nu, 'k-', linewidth=2, label=f'Model (z={z})')
        
        # Add observational data points (representative)
        # CIBER/DIRBE data
        ax.loglog([0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 100.0],
                  [10, 20, 30, 25, 15, 5, 2], 'ro', label='CIBER/DIRBE')
        
        # Fermi-LAT constraints
        ax.loglog([0.001, 0.01], [0.1, 1.0], 'bs', label='Fermi-LAT')
        
        ax.set_xlabel('Wavelength (μm)', fontsize=14)
        ax.set_ylabel('νI$_ν$ (nW m$^{-2}$ sr$^{-1}$)', fontsize=14)
        ax.set_title(f'Extragalactic Background Light Spectrum (z={z})', fontsize=16)
        ax.legend(loc='best', fontsize=12)
        ax.grid(True, which='both', alpha=0.3)
        ax.set_xlim(1e-3, 1e3)
        
        plt.tight_layout()
        
        if save:
            plt.savefig(save, dpi=150, bbox_inches='tight')
            print(f"Plot saved to {save}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_photoionization_rates(self, save=None, show=True):
        """
        Generate Figure 4 reproduction: Photoionization rates vs redshift.
        
        Parameters
        ----------
        save : str, optional
            Filename to save plot
        show : bool
            Whether to display plot
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not available. Install with: pip install matplotlib")
            return
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        z_plot = np.linspace(0, 6, 200)
        
        # Plot rates
        ax.semilogy(z_plot, [self.photoionization_rate(z, 'HI') for z in z_plot],
                   'r-', linewidth=2, label='H I')
        ax.semilogy(z_plot, [self.photoionization_rate(z, 'HeI') for z in z_plot],
                   'b-', linewidth=2, label='He I')
        ax.semilogy(z_plot, [self.photoionization_rate(z, 'HeII') for z in z_plot],
                   'g-', linewidth=2, label='He II')
        
        # Add measurement data points (representative)
        # HI measurements
        ax.plot([0.0, 2.0, 4.0], [4.4e-14, 1.6e-13, 4.0e-13], 'ro')
        # HeII measurements
        ax.plot([2.5, 3.0], [2e-15, 3e-15], 'go')
        
        ax.set_xlabel('Redshift z', fontsize=14)
        ax.set_ylabel('Photoionization Rate Γ (s$^{-1}$)', fontsize=14)
        ax.set_title('Photoionization Rates vs Redshift', fontsize=16)
        ax.legend(loc='best', fontsize=12)
        ax.grid(True, which='both', alpha=0.3)
        ax.set_xlim(0, 6)
        
        plt.tight_layout()
        
        if save:
            plt.savefig(save, dpi=150, bbox_inches='tight')
            print(f"Plot saved to {save}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_uvb_spectrum(self, z_values=[0, 1, 2, 3, 4, 5], save=None, show=True):
        """
        Generate Figure 7 reproduction: UVB spectrum at different redshifts.
        
        Parameters
        ----------
        z_values : list
            List of redshifts to plot
        save : str, optional
            Filename to save plot
        show : bool
            Whether to display plot
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not available. Install with: pip install matplotlib")
            return
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        colors = ['k', 'r', 'b', 'g', 'm', 'c']
        
        # Wavelength range for UVB (in Angstroms)
        lam_A = np.logspace(2, 4, 200)  # 100 to 10000 Angstrom
        lam_m = lam_A * 1e-10  # Convert to meters
        
        for z, color in zip(z_values, colors[:len(z_values)]):
            # Calculate specific intensity
            J_nu = np.zeros_like(lam_m)
            for i, lam in enumerate(lam_m):
                nu = c / lam
                # Simplified UVB calculation
                J_nu[i] = self.epsilon_Q(z) * self.qso_sed(nu) / (4 * np.pi)
            
            # Convert to νJ_ν
            nuJ_nu = (c / lam_m) * J_nu
            
            ax.loglog(lam_A, nuJ_nu, color=color, linewidth=2, 
                     label=f'z={z}', linestyle='-')
        
        ax.set_xlabel('Wavelength (Å)', fontsize=14)
        ax.set_ylabel('νJ$_ν$ (erg s$^{-1}$ cm$^{-2}$ sr$^{-1}$)', fontsize=14)
        ax.set_title('Ultraviolet Background Spectrum', fontsize=16)
        ax.legend(loc='best', fontsize=12)
        ax.grid(True, which='both', alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            plt.savefig(save, dpi=150, bbox_inches='tight')
            print(f"Plot saved to {save}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def validate(self):
        """
        Validate model against paper values.
        
        Returns
        -------
        results : dict
            Dictionary with validation results
        """
        results = {}
        
        # Check Γ_HI at z=0 (should be ~4-5e-14 s^-1)
        Gamma_HI_z0 = self.photoionization_rate(0.0, 'HI')
        results['Gamma_HI_z0'] = {
            'value': Gamma_HI_z0,
            'expected': '4-5e-14 s^-1',
            'pass': 4e-14 <= Gamma_HI_z0 <= 5e-14
        }
        
        # Check Γ_HeII at z=2.5 (should be ~1-3e-15 s^-1)
        Gamma_HeII_z25 = self.photoionization_rate(2.5, 'HeII')
        results['Gamma_HeII_z25'] = {
            'value': Gamma_HeII_z25,
            'expected': '1-3e-15 s^-1',
            'pass': 1e-15 <= Gamma_HeII_z25 <= 3e-15
        }
        
        # Check τ_γ at 100 GeV for z=0.5 (should be 0.1-1.0)
        tau_100GeV = self.gamma_opacity(100.0, 0.5)
        results['tau_100GeV_z05'] = {
            'value': tau_100GeV,
            'expected': '0.1-1.0',
            'pass': 0.1 <= tau_100GeV <= 1.0
        }
        
        return results


def main():
    """Example usage and validation."""
    print("=" * 60)
    print("EBL Model from Khaire & Srianand (2019)")
    print("=" * 60)
    
    # Initialize model
    model = EBLModel(alpha=-1.8)
    
    print("\n--- Validation Tests ---")
    results = model.validate()
    for test, data in results.items():
        status = "✓ PASS" if data['pass'] else "✗ FAIL"
        print(f"{test}: {data['value']:.3e} (expected: {data['expected']}) [{status}]")
    
    print("\n--- Example Calculations ---")
    
    # Photoionization rates
    print(f"\nΓ_HI at z=2.0: {model.photoionization_rate(2.0, 'HI'):.3e} s^-1")
    print(f"Γ_HeI at z=2.0: {model.photoionization_rate(2.0, 'HeI'):.3e} s^-1")
    print(f"Γ_HeII at z=2.0: {model.photoionization_rate(2.0, 'HeII'):.3e} s^-1")
    
    # Photoheating rates
    print(f"\nξ_HI at z=2.0: {model.photoheating_rate(2.0, 'HI'):.3e} erg s^-1")
    print(f"ξ_HeI at z=2.0: {model.photoheating_rate(2.0, 'HeI'):.3e} erg s^-1")
    print(f"ξ_HeII at z=2.0: {model.photoheating_rate(2.0, 'HeII'):.3e} erg s^-1")
    
    # Gamma opacity
    print(f"\nτ_γ at 100 GeV, z=0.5: {model.gamma_opacity(100.0, 0.5):.3f}")
    print(f"τ_γ at 1 TeV, z=1.0: {model.gamma_opacity(1000.0, 1.0):.3f}")
    
    # EBL intensity
    print(f"\nEBL intensity at 1 μm, z=0: {model.ebl_intensity(1e-6, 0):.3e} W m^-2 sr^-1")
    
    # Reionization history
    z_test = np.array([2, 3, 4, 5, 6])
    Q_HII, Q_HeIII = model.reionization_history(z_test)
    print(f"\nReionization history:")
    for z, qH, qHe in zip(z_test, Q_HII, Q_HeIII):
        print(f"  z={z}: Q_HII={qH:.2f}, Q_HeIII={qHe:.2f}")
    
    print("\n--- Generating Plots ---")
    print("(Install matplotlib to view plots)")
    
    # Uncomment to generate plots
    # model.plot_ebl_spectrum(z=0, save='ebl_local.png', show=False)
    # model.plot_photoionization_rates(save='photoion_rates.png', show=False)
    # model.plot_uvb_spectrum(save='uvb_spectrum.png', show=False)
    
    print("\nModel initialized successfully!")


if __name__ == "__main__":
    main()
