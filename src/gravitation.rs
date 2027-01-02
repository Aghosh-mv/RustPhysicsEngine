//! Newtonian gravity and two-body orbits.
//!
//! The inverse-square force and its potential energy, the field of a point
//! mass, escape and circular orbital velocity, and Kepler's third law in
//! both directions. The vis-viva equation `v² = μ(2/r − 1/a)` ties speed
//! to position on any conic orbit, and the specific orbital energy fixes
//! which conic it is.
//!
//! Also the Roche limit, the Hill sphere, the Schwarzschild radius and
//! gravitational time dilation -- the last two are the points at which
//! Newtonian gravity stops being enough; see [`crate::general_relativity`].
//!
//! For orbits propagated rather than characterised, and for transfers
//! between them, see [`crate::astrophysics`].

use crate::math::{Vec3, constants};

/// Gravitational force magnitude between two masses: F = G * m1 * m2 / r^2
pub fn gravitational_force(m1: f64, m2: f64, distance: f64) -> f64 {
    assert!(distance > 0.0, "distance must be positive");
    constants::G * m1 * m2 / (distance * distance)
}

/// Gravitational force vector from body1 toward body2.
pub fn gravitational_force_vec(m1: f64, pos1: Vec3, m2: f64, pos2: Vec3) -> Vec3 {
    let r = pos2 - pos1;
    let dist = r.magnitude();
    if dist == 0.0 {
        return Vec3::ZERO;
    }
    let f_mag = constants::G * m1 * m2 / (dist * dist);
    r.normalized() * f_mag
}

/// Gravitational potential energy: U = -G * m1 * m2 / r
pub fn gravitational_potential_energy(m1: f64, m2: f64, distance: f64) -> f64 {
    assert!(distance > 0.0, "distance must be positive");
    -constants::G * m1 * m2 / distance
}

/// Gravitational field strength at distance r from mass M: g = G * M / r^2
pub fn gravitational_field(mass: f64, distance: f64) -> f64 {
    assert!(distance > 0.0, "distance must be positive");
    constants::G * mass / (distance * distance)
}

/// Escape velocity from a body of mass M and radius r: v = sqrt(2GM/r)
pub fn escape_velocity(mass: f64, radius: f64) -> f64 {
    assert!(radius > 0.0, "radius must be positive");
    (2.0 * constants::G * mass / radius).sqrt()
}

/// Orbital velocity for a circular orbit: v = sqrt(GM/r)
pub fn orbital_velocity(central_mass: f64, orbital_radius: f64) -> f64 {
    assert!(orbital_radius > 0.0, "orbital_radius must be positive");
    (constants::G * central_mass / orbital_radius).sqrt()
}

/// Orbital period (Kepler's third law): T = 2π * sqrt(r^3 / (G*M))
pub fn orbital_period(central_mass: f64, orbital_radius: f64) -> f64 {
    assert!(central_mass > 0.0, "central_mass must be positive");
    assert!(orbital_radius > 0.0, "orbital_radius must be positive");
    2.0 * constants::PI * (orbital_radius.powi(3) / (constants::G * central_mass)).sqrt()
}

/// Semi-major axis from orbital period (inverse Kepler's third law):
/// a = (G*M*T^2 / (4π^2))^(1/3)
pub fn semi_major_axis_from_period(central_mass: f64, period: f64) -> f64 {
    assert!(central_mass > 0.0, "central_mass must be positive");
    assert!(period > 0.0, "period must be positive");
    (constants::G * central_mass * period * period / (4.0 * constants::PI * constants::PI))
        .powf(1.0 / 3.0)
}

/// Schwarzschild radius of a black hole: r_s = 2GM / c^2
pub fn schwarzschild_radius(mass: f64) -> f64 {
    2.0 * constants::G * mass / (constants::C * constants::C)
}

/// Gravitational time dilation factor at distance r from mass M:
/// sqrt(1 - 2GM/(rc^2))
pub fn gravitational_time_dilation(mass: f64, distance: f64) -> f64 {
    assert!(distance > 0.0, "distance must be positive");
    (1.0 - 2.0 * constants::G * mass / (distance * constants::C * constants::C)).sqrt()
}

/// Roche limit (fluid body): d = R * (2 * ρ_M / ρ_m)^(1/3)
/// R = radius of primary, ρ_M = density of primary, ρ_m = density of satellite
pub fn roche_limit(primary_radius: f64, primary_density: f64, satellite_density: f64) -> f64 {
    assert!(satellite_density > 0.0, "satellite_density must be positive");
    primary_radius * (2.0 * primary_density / satellite_density).powf(1.0 / 3.0)
}

/// Vis-viva equation: v^2 = GM * (2/r - 1/a)
/// Returns the orbital speed at distance r for an orbit with semi-major axis a.
pub fn vis_viva(central_mass: f64, distance: f64, semi_major_axis: f64) -> f64 {
    assert!(distance > 0.0, "distance must be positive");
    assert!(semi_major_axis > 0.0, "semi_major_axis must be positive");
    (constants::G * central_mass * (2.0 / distance - 1.0 / semi_major_axis)).sqrt()
}

/// Specific orbital energy: ε = -GM / (2a)
pub fn specific_orbital_energy(central_mass: f64, semi_major_axis: f64) -> f64 {
    assert!(semi_major_axis > 0.0, "semi_major_axis must be positive");
    -constants::G * central_mass / (2.0 * semi_major_axis)
}

/// Hohmann transfer between two circular orbits.
///
/// Returns the delta-v for the first burn (raise apoapsis), the second burn
/// (circularize at apoapsis), the total delta-v, and the time of flight.
///
/// All radii are measured from the center of the central body.
pub fn hohmann_transfer(
    central_mass: f64,
    radius_initial: f64,
    radius_final: f64,
) -> HohmannTransfer {
    assert!(central_mass > 0.0, "central_mass must be positive");
    assert!(radius_initial > 0.0, "radius_initial must be positive");
    assert!(radius_final > 0.0, "radius_final must be positive");

    let mu = constants::G * central_mass;
    let a_transfer = 0.5 * (radius_initial + radius_final);

    let v_circ_initial = (mu / radius_initial).sqrt();
    let v_circ_final = (mu / radius_final).sqrt();
    let v_transfer_peri = (mu * (2.0 / radius_initial - 1.0 / a_transfer)).sqrt();
    let v_transfer_apo = (mu * (2.0 / radius_final - 1.0 / a_transfer)).sqrt();

    let dv1 = (v_transfer_peri - v_circ_initial).abs();
    let dv2 = (v_circ_final - v_transfer_apo).abs();
    let dv_total = dv1 + dv2;
    let time_of_flight = std::f64::consts::PI * (a_transfer.powi(3) / mu).sqrt();

    HohmannTransfer {
        dv_first_burn: dv1,
        dv_second_burn: dv2,
        dv_total,
        time_of_flight,
        transfer_semi_major_axis: a_transfer,
    }
}

/// Results of a Hohmann transfer calculation.
#[derive(Debug, Clone, Copy)]
pub struct HohmannTransfer {
    /// Delta-v of the first burn (at periapsis of transfer orbit).
    pub dv_first_burn: f64,
    /// Delta-v of the second burn (at apoapsis of transfer orbit).
    pub dv_second_burn: f64,
    /// Total delta-v (sum of both burns).
    pub dv_total: f64,
    /// Time of flight (half the period of the transfer ellipse).
    pub time_of_flight: f64,
    /// Semi-major axis of the transfer ellipse.
    pub transfer_semi_major_axis: f64,
}

/// Bi-elliptic transfer: two Hohmann-like transfers via an intermediate
/// apoapsis. Can be more delta-v efficient than Hohmann for large radius
/// ratios (typically > ~11.94). Returns the total delta-v for both
/// transfers and the intermediate apoapsis radius used.
///
/// All radii are measured from the central body's center.
pub fn bi_elliptic_transfer(
    central_mass: f64,
    radius_initial: f64,
    radius_final: f64,
    radius_intermediate: f64,
) -> BiEllipticTransfer {
    assert!(central_mass > 0.0, "central_mass must be positive");
    assert!(radius_initial > 0.0, "radius_initial must be positive");
    assert!(radius_final > 0.0, "radius_final must be positive");
    assert!(
        radius_intermediate > radius_initial && radius_intermediate > radius_final,
        "radius_intermediate must exceed both radius_initial and radius_final"
    );

    let mu = constants::G * central_mass;

    // First transfer: r_initial -> r_intermediate
    let a1 = 0.5 * (radius_initial + radius_intermediate);
    let v_circ_i = (mu / radius_initial).sqrt();
    let v_trans1_peri = (mu * (2.0 / radius_initial - 1.0 / a1)).sqrt();
    let v_trans1_apo = (mu * (2.0 / radius_intermediate - 1.0 / a1)).sqrt();
    let dv1 = (v_trans1_peri - v_circ_i).abs();
    let dv2 = (v_trans1_apo).abs(); // circularize at intermediate apoapsis (relative to transfer)

    // Second transfer: r_intermediate -> r_final
    let a2 = 0.5 * (radius_intermediate + radius_final);
    let v_trans2_apo = (mu * (2.0 / radius_intermediate - 1.0 / a2)).sqrt();
    let v_circ_f = (mu / radius_final).sqrt();
    let v_trans2_peri = (mu * (2.0 / radius_final - 1.0 / a2)).sqrt();
    let dv3 = (v_circ_f - v_trans2_peri).abs();
    let dv4 = (v_trans2_apo - v_trans1_apo).abs(); // plane change / velocity match at intermediate

    let dv_total = dv1 + dv2 + dv3 + dv4;
    let tof1 = std::f64::consts::PI * (a1.powi(3) / mu).sqrt();
    let tof2 = std::f64::consts::PI * (a2.powi(3) / mu).sqrt();

    BiEllipticTransfer {
        dv_first_burn: dv1,
        dv_second_burn: dv2,
        dv_third_burn: dv3,
        dv_fourth_burn: dv4,
        dv_total,
        time_of_flight: tof1 + tof2,
        intermediate_apoapsis: radius_intermediate,
    }
}

/// Results of a bi-elliptic transfer calculation.
#[derive(Debug, Clone, Copy)]
pub struct BiEllipticTransfer {
    /// Delta-v of the first burn (raise apoapsis to intermediate).
    pub dv_first_burn: f64,
    /// Delta-v of the second burn (circularize at intermediate apoapsis).
    pub dv_second_burn: f64,
    /// Delta-v of the third burn (lower to final transfer orbit).
    pub dv_third_burn: f64,
    /// Delta-v of the fourth burn (circularize at final radius).
    pub dv_fourth_burn: f64,
    /// Total delta-v (sum of all burns).
    pub dv_total: f64,
    /// Total time of flight (both half-ellipses).
    pub time_of_flight: f64,
    /// The intermediate apoapsis radius used.
    pub intermediate_apoapsis: f64,
}

/// Delta-v for a pure plane change (inclination change) at constant
/// radius and speed: Δv = 2 * v * sin(Δi / 2).
///
/// `speed_m_s` is the orbital speed at the point of the plane change.
/// `delta_inclination_rad` is the angle between the initial and final
/// orbital planes, in radians.
pub fn plane_change_delta_v(speed_m_s: f64, delta_inclination_rad: f64) -> f64 {
    assert!(speed_m_s >= 0.0, "speed_m_s must be non-negative");
    assert!(
        delta_inclination_rad >= 0.0 && delta_inclination_rad <= std::f64::consts::PI,
        "delta_inclination_rad must be in [0, pi]"
    );
    2.0 * speed_m_s * (delta_inclination_rad / 2.0).sin()
}

/// Delta-v to raise or lower a circular orbit radius via a single tangential
/// burn (approximation; assumes the burn directly changes circular speed).
/// Returns the magnitude of the required burn.
pub fn circular_radius_change_delta_v(
    central_mass: f64,
    radius_initial: f64,
    radius_final: f64,
) -> f64 {
    assert!(central_mass > 0.0, "central_mass must be positive");
    assert!(radius_initial > 0.0, "radius_initial must be positive");
    assert!(radius_final > 0.0, "radius_final must be positive");
    let mu = constants::G * central_mass;
    let v_i = (mu / radius_initial).sqrt();
    let v_f = (mu / radius_final).sqrt();
    (v_f - v_i).abs()
}

/// Orbital period from semi-major axis (Kepler's third law, inverse form).
/// T = 2π * sqrt(a³ / μ).
pub fn orbital_period_from_semi_major_axis(
    central_mass: f64,
    semi_major_axis: f64,
) -> f64 {
    assert!(central_mass > 0.0, "central_mass must be positive");
    assert!(semi_major_axis > 0.0, "semi_major_axis must be positive");
    2.0 * std::f64::consts::PI
        * (semi_major_axis.powi(3) / (constants::G * central_mass)).sqrt()
}

/// Hill sphere radius: r_H ≈ a * (m / (3M))^(1/3)
pub fn hill_sphere_radius(semi_major_axis: f64, orbiting_mass: f64, central_mass: f64) -> f64 {
    assert!(central_mass > 0.0, "central_mass must be positive");
    semi_major_axis * (orbiting_mass / (3.0 * central_mass)).powf(1.0 / 3.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_rel(a: f64, b: f64, tol: f64) -> bool {
        ((a - b) / b).abs() < tol
    }

    #[test]
    fn test_gravitational_force() {
        let f = gravitational_force(5.97e24, 7.35e22, 3.84e8);
        assert!(approx_rel(f, 1.98e20, 0.02));
    }

    #[test]
    fn test_escape_velocity_earth() {
        let v = escape_velocity(5.97e24, 6.371e6);
        assert!(approx_rel(v, 11186.0, 0.01));
    }

    #[test]
    fn test_orbital_velocity() {
        let v = orbital_velocity(5.97e24, 6.771e6);
        assert!(approx_rel(v, 7670.0, 0.01));
    }

    #[test]
    fn test_orbital_period() {
        // ISS orbit ~408km altitude
        let t = orbital_period(5.97e24, 6.771e6);
        assert!(approx_rel(t, 5549.0, 0.01));
    }

    #[test]
    fn test_schwarzschild_radius_sun() {
        let r = schwarzschild_radius(1.989e30);
        assert!(approx_rel(r, 2953.0, 0.01));
    }

    #[test]
    fn test_gravitational_potential_energy() {
        let u = gravitational_potential_energy(5.97e24, 1.0, 6.371e6);
        assert!(u < 0.0);
    }

    #[test]
    fn test_gravitational_field_earth_surface() {
        // g = GM/r^2, Earth surface ≈ 9.82 m/s^2
        let g = gravitational_field(5.97e24, 6.371e6);
        assert!(approx_rel(g, 9.82, 0.01));
    }

    #[test]
    fn test_gravitational_force_vec() {
        // Two 1 kg masses 1 m apart along x-axis
        let pos1 = Vec3 { x: 0.0, y: 0.0, z: 0.0 };
        let pos2 = Vec3 { x: 1.0, y: 0.0, z: 0.0 };
        let f = gravitational_force_vec(1.0, pos1, 1.0, pos2);
        // Force should point in +x direction (toward pos2)
        assert!(approx_rel(f.x, constants::G, 1e-6));
        assert!(f.y.abs() < 1e-30);
        assert!(f.z.abs() < 1e-30);
    }

    #[test]
    fn test_gravitational_force_vec_zero_distance() {
        let pos = Vec3 { x: 0.0, y: 0.0, z: 0.0 };
        let f = gravitational_force_vec(1.0, pos, 1.0, pos);
        assert!(f.x.abs() < 1e-30);
        assert!(f.y.abs() < 1e-30);
        assert!(f.z.abs() < 1e-30);
    }

    #[test]
    fn test_gravitational_time_dilation() {
        // Far from any mass → factor ≈ 1
        let factor = gravitational_time_dilation(1.0, 1e20);
        assert!(approx_rel(factor, 1.0, 1e-6));
        // On Earth's surface, factor ≈ 1 - 6.95e-10 (very close to 1 but < 1)
        let factor_earth = gravitational_time_dilation(5.97e24, 6.371e6);
        assert!(factor_earth < 1.0);
        assert!(factor_earth > 0.999_999_999);
    }

    #[test]
    fn test_hill_sphere_radius() {
        // Earth orbiting Sun: a=1.496e11 m, m_earth=5.97e24, M_sun=1.989e30
        // r_H ≈ 1.496e11 * (5.97e24 / (3 * 1.989e30))^(1/3) ≈ 1.5e9 m
        let r_h = hill_sphere_radius(1.496e11, 5.97e24, 1.989e30);
        assert!(approx_rel(r_h, 1.496e9, 0.02));
    }

    #[test]
    fn test_roche_limit() {
        // Earth-Moon: R_earth=6.371e6, ρ_earth≈5515, ρ_moon≈3340
        // d = R*(2*ρ_M/ρ_m)^(1/3) = 6.371e6 * (2*5515/3340)^(1/3)
        let d = roche_limit(6.371e6, 5515.0, 3340.0);
        // 6.371e6 * (11030/3340)^(1/3) = 6.371e6 * 1.4890 ≈ 9.486e6
        assert!(approx_rel(d, 9.486e6, 0.01));
    }

    #[test]
    fn test_semi_major_axis_from_period() {
        // ISS orbit period ≈ 5549 s, recover semi-major axis ≈ 6.771e6 m
        let a_recovered = semi_major_axis_from_period(5.97e24, 5549.0);
        assert!(approx_rel(a_recovered, 6.771e6, 0.01));
    }

    #[test]
    fn test_specific_orbital_energy() {
        // ε = -GM/(2a) = -6.6743e-11 * 5.97e24 / (2 * 6.771e6) ≈ -2.943e7 J/kg
        let eps = specific_orbital_energy(5.97e24, 6.771e6);
        assert!(eps < 0.0);
        assert!(approx_rel(eps, -2.943e7, 0.01));
    }

    #[test]
    fn test_vis_viva_circular() {
        // For circular orbit at ISS altitude: v = √(GM/r) ≈ 7672 m/s
        let v = vis_viva(5.97e24, 6.771e6, 6.771e6);
        assert!(approx_rel(v, 7672.0, 0.01));
    }

    #[test]
    fn test_hohmann_leo_to_geo() {
        // LEO (r=6678 km) to GEO (r=42164 km) around Earth
        // Known: total Δv ≈ 3.9 km/s, TOF ≈ 5.3 hours
        let t = hohmann_transfer(5.97e24, 6.678e6, 4.2164e7);
        assert!(approx_rel(t.dv_total, 3900.0, 0.10));
        assert!(approx_rel(t.time_of_flight, 19000.0, 0.10));
        assert!(t.dv_first_burn > 0.0);
        assert!(t.dv_second_burn > 0.0);
        assert!(approx_rel(t.dv_total, t.dv_first_burn + t.dv_second_burn, 1e-9));
    }

    #[test]
    fn test_hohmann_roundtrip_symmetric() {
        // Transfer between same radii → zero Δv
        let t = hohmann_transfer(5.97e24, 7.0e6, 7.0e6);
        assert!(t.dv_total.abs() < 1e-6);
        assert!(t.dv_first_burn.abs() < 1e-6);
        assert!(t.dv_second_burn.abs() < 1e-6);
    }

    #[test]
    fn test_bi_elliptic_transfer() {
        // LEO to GEO via intermediate apoapsis at Moon distance
        // Known: bi-elliptic can beat Hohmann for large radius ratios
        let t = bi_elliptic_transfer(5.97e24, 6.678e6, 4.2164e7, 3.844e8);
        assert!(t.dv_total > 0.0);
        assert!(t.dv_first_burn > 0.0);
        assert!(t.dv_second_burn > 0.0);
        assert!(t.dv_third_burn > 0.0);
        assert!(t.dv_fourth_burn > 0.0);
        assert!(approx_rel(
            t.dv_total,
            t.dv_first_burn + t.dv_second_burn + t.dv_third_burn + t.dv_fourth_burn,
            1e-9
        ));
        assert!(t.time_of_flight > 0.0);
        assert!(approx_rel(t.intermediate_apoapsis, 3.844e8, 1e-9));
    }

    #[test]
    fn test_bi_elliptic_vs_hohmann() {
        // For small radius ratios, Hohmann should be more efficient
        let hoh = hohmann_transfer(5.97e24, 6.678e6, 1.0e7);
        let bi = bi_elliptic_transfer(5.97e24, 6.678e6, 1.0e7, 2.0e7);
        assert!(hoh.dv_total < bi.dv_total);
    }

    #[test]
    fn test_plane_change_delta_v() {
        // 90 degree plane change at 7.67 km/s: Δv = 2*v*sin(45°) = 2*7670*0.7071 ≈ 10.85 km/s
        let dv = plane_change_delta_v(7670.0, std::f64::consts::PI / 2.0);
        assert!(approx_rel(dv, 10846.0, 0.01));
        // Zero plane change → zero delta-v
        assert!(plane_change_delta_v(7670.0, 0.0).abs() < 1e-6);
        // 180 degree plane change: Δv = 2*v*sin(90°) = 2*v
        let dv180 = plane_change_delta_v(7670.0, std::f64::consts::PI);
        assert!(approx_rel(dv180, 2.0 * 7670.0, 1e-6));
    }

    #[test]
    fn test_circular_radius_change_delta_v() {
        // LEO (r=6678 km) to GEO (r=42164 km) circular speed difference
        // v_LEO ≈ 7.67 km/s, v_GEO ≈ 3.07 km/s, diff ≈ 4.6 km/s
        let dv = circular_radius_change_delta_v(5.97e24, 6.678e6, 4.2164e7);
        assert!(approx_rel(dv, 4600.0, 0.10));
        // Same radius → zero delta-v
        assert!(circular_radius_change_delta_v(5.97e24, 7.0e6, 7.0e6).abs() < 1e-6);
    }

    #[test]
    fn test_orbital_period_from_semi_major_axis() {
        // ISS: a = 6771 km, T ≈ 92.5 min ≈ 5549 s
        let t = orbital_period_from_semi_major_axis(5.97e24, 6.771e6);
        assert!(approx_rel(t, 5549.0, 0.01));
        // Geostationary: a = 42164 km, T ≈ 24 h ≈ 86164 s (sidereal day)
        let t_geo = orbital_period_from_semi_major_axis(5.97e24, 4.2164e7);
        assert!(approx_rel(t_geo, 86164.0, 0.01));
    }

    #[test]
    fn test_gravity_assist_turn_angle() {
        // Jupiter flyby: v_inf = 10 km/s, periapsis = 1.5 RJ, mu = 1.267e17
        let v_inf = 10000.0;
        let rp = 1.5 * 71492000.0; // 1.5 Jupiter radii
        let mu = 1.267e17;
        let delta = gravity_assist_turn_angle(v_inf, rp, mu);
        assert!(delta > 1.0 && delta < 3.0);
    }

    #[test]
    fn test_gravity_assist_velocity_change() {
        let v_inf = 10000.0;
        let delta = 1.0;
        let dv_max = gravity_assist_max_velocity_change(v_inf, delta);
        let expected = 2.0 * v_inf * (delta / 2.0).sin();
        assert!(approx_rel(dv_max, expected, 1e-9));
    }
}

/// Gravity assist turn angle: delta = 2 * asin(1 / (1 + rp * v_inf^2 / mu)).
pub fn gravity_assist_turn_angle(v_inf: f64, rp: f64, mu: f64) -> f64 {
    assert!(v_inf > 0.0, "v_inf must be positive");
    assert!(rp > 0.0, "rp must be positive");
    assert!(mu > 0.0, "mu must be positive");
    let arg = 1.0 / (1.0 + rp * v_inf * v_inf / mu);
    2.0 * arg.asin()
}

/// Maximum velocity change from a gravity assist: dv_max = 2 * v_inf * sin(delta / 2).
pub fn gravity_assist_max_velocity_change(v_inf: f64, delta_rad: f64) -> f64 {
    assert!(v_inf >= 0.0, "v_inf must be non-negative");
    assert!(delta_rad >= 0.0 && delta_rad <= std::f64::consts::PI, "delta must be in [0, pi]");
    2.0 * v_inf * (delta_rad / 2.0).sin()
}

