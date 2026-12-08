CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE EXTENSION IF NOT EXISTS timescaledb;

-- 1. Користувачі та ролі (RBAC)
CREATE TABLE IF NOT EXISTS users (
    user_id UUID PRIMARY KEY DEFAULT gen_random_uuid (),
    email VARCHAR(120) NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    role VARCHAR(20) NOT NULL DEFAULT 'operator' CHECK (
        role IN ('admin', 'operator', 'viewer')
    ),
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 2. Будівлі
CREATE TABLE IF NOT EXISTS buildings (
    building_id UUID PRIMARY KEY DEFAULT gen_random_uuid (),
    owner_user_id UUID NOT NULL REFERENCES users (user_id) ON DELETE RESTRICT,
    name VARCHAR(150) NOT NULL,
    area_m2 NUMERIC(10, 2) NOT NULL CHECK (area_m2 > 0),
    tariff_group VARCHAR(30) NOT NULL DEFAULT 'RDN_RETAIL_2026',
    lat NUMERIC(8, 5) NOT NULL CHECK (lat BETWEEN -90 AND 90),
    lon NUMERIC(8, 5) NOT NULL CHECK (lon BETWEEN -180 AND 180),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 3. Теплові зони та ідентифіковані параметри моделі 1R1C
CREATE TABLE IF NOT EXISTS thermal_zones (
    zone_id UUID PRIMARY KEY DEFAULT gen_random_uuid (),
    building_id UUID NOT NULL REFERENCES buildings (building_id) ON DELETE CASCADE,
    name VARCHAR(100) NOT NULL,
    p_el_max_kw NUMERIC(6, 2) NOT NULL CHECK (p_el_max_kw > 0),
    t_min_work_c NUMERIC(4, 2) NOT NULL DEFAULT 20.00 CHECK (
        t_min_work_c BETWEEN 14.0 AND 26.0
    ),
    t_max_work_c NUMERIC(4, 2) NOT NULL DEFAULT 23.00 CHECK (
        t_max_work_c BETWEEN 16.0 AND 28.0
    ),
    rc_a DOUBLE PRECISION CHECK (rc_a BETWEEN 0.5 AND 0.9999),
    rc_b DOUBLE PRECISION CHECK (rc_b > 0),
    rc_d DOUBLE PRECISION CHECK (
        rc_d > 0
        AND rc_d < 0.5
    ),
    rc_e DOUBLE PRECISION CHECK (rc_e >= 0),
    bms_endpoint VARCHAR(120),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT chk_comfort_corridor CHECK (
        t_min_work_c + 0.50 <= t_max_work_c
    )
);

-- 4. Телеметрія BMS (гіпертаблиця TimescaleDB)
CREATE TABLE IF NOT EXISTS telemetry_readings (
    zone_id UUID NOT NULL REFERENCES thermal_zones (zone_id) ON DELETE CASCADE,
    ts_utc TIMESTAMPTZ NOT NULL,
    t_in_meas_c NUMERIC(5, 2) NOT NULL CHECK (
        t_in_meas_c BETWEEN -10.0 AND 50.0
    ),
    p_el_actual_kw NUMERIC(6, 2) NOT NULL CHECK (p_el_actual_kw >= 0),
    cop_est NUMERIC(4, 2) CHECK (cop_est BETWEEN 1.0 AND 6.0),
    is_work_hour BOOLEAN NOT NULL DEFAULT FALSE,
    PRIMARY KEY (zone_id, ts_utc)
);

SELECT create_hypertable (
        'telemetry_readings', 'ts_utc', chunk_time_interval = > INTERVAL '30 days', if_not_exists = > TRUE
    );

-- 5. Прогнози погоди Open-Meteo (гіпертаблиця TimescaleDB)
CREATE TABLE IF NOT EXISTS weather_forecasts (
    building_id UUID NOT NULL REFERENCES buildings (building_id) ON DELETE CASCADE,
    ts_utc TIMESTAMPTZ NOT NULL,
    t_out_c NUMERIC(5, 2) NOT NULL CHECK (
        t_out_c BETWEEN -50.0 AND 60.0
    ),
    solar_wm2 NUMERIC(7, 2) NOT NULL CHECK (solar_wm2 >= 0),
    source VARCHAR(40) NOT NULL DEFAULT 'open-meteo',
    PRIMARY KEY (building_id, ts_utc)
);

SELECT create_hypertable (
        'weather_forecasts', 'ts_utc', chunk_time_interval = > INTERVAL '30 days', if_not_exists = > TRUE
    );

-- 6. Погодинні ціни РДН та кінцевий тариф споживача (гіпертаблиця TimescaleDB)
CREATE TABLE IF NOT EXISTS price_schedules (
    tariff_zone VARCHAR(20) NOT NULL DEFAULT 'UA_IPS',
    ts_utc TIMESTAMPTZ NOT NULL,
    rdn_uah_kwh NUMERIC(8, 4) NOT NULL CHECK (rdn_uah_kwh >= 0),
    surcharge_uah_kwh NUMERIC(8, 4) NOT NULL DEFAULT 2.4000 CHECK (surcharge_uah_kwh >= 0),
    final_uah_kwh NUMERIC(8, 4) NOT NULL,
    price_cap_flag BOOLEAN NOT NULL DEFAULT FALSE,
    PRIMARY KEY (tariff_zone, ts_utc),
    CONSTRAINT chk_final_price_ge_rdn CHECK (final_uah_kwh >= rdn_uah_kwh)
);

SELECT create_hypertable (
        'price_schedules', 'ts_utc', chunk_time_interval = > INTERVAL '30 days', if_not_exists = > TRUE
    );

-- 7. Журнал тактів оптимізації MPC
CREATE TABLE IF NOT EXISTS mpc_runs (
    run_id BIGSERIAL PRIMARY KEY,
    zone_id UUID NOT NULL REFERENCES thermal_zones (zone_id) ON DELETE RESTRICT,
    ts_utc TIMESTAMPTZ NOT NULL,
    horizon_h SMALLINT NOT NULL CHECK (horizon_h IN (6, 12, 24, 48)),
    model_type VARCHAR(20) NOT NULL CHECK (
        model_type IN (
            '1R1C',
            'HYBRID_RC_ML',
            'RBC_FALLBACK'
        )
    ),
    p_cmd_kw NUMERIC(6, 2) NOT NULL CHECK (p_cmd_kw >= 0),
    solve_time_ms NUMERIC(7, 2) NOT NULL CHECK (solve_time_ms >= 0),
    solver_status VARCHAR(25) NOT NULL,
    fallback_used BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE INDEX IF NOT EXISTS idx_mpc_zone_ts ON mpc_runs (zone_id, ts_utc DESC);

-- 8. Журнал подій модуля безпеки та аудиту
CREATE TABLE IF NOT EXISTS safety_events (
    event_id BIGSERIAL PRIMARY KEY,
    run_id BIGINT REFERENCES mpc_runs (run_id) ON DELETE RESTRICT,
    zone_id UUID NOT NULL REFERENCES thermal_zones (zone_id) ON DELETE RESTRICT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    severity VARCHAR(16) NOT NULL CHECK (
        severity IN ('INFO', 'WARN', 'CRIT')
    ),
    reason_code VARCHAR(40) NOT NULL,
    fallback_p_kw NUMERIC(6, 2) CHECK (fallback_p_kw >= 0)
);

-- ============================================================================
-- ТРИГЕРИ ЗАБЕЗПЕЧЕННЯ ЦІЛІСНОСТІ ТА АУДИТУ
-- ============================================================================

-- Тригер 1: автоматичний запис інциденту безпеки при активації fallback
CREATE OR REPLACE FUNCTION fn_mpc_fallback_audit()
RETURNS TRIGGER AS $$
BEGIN
    INSERT INTO safety_events (run_id, zone_id, severity, reason_code, fallback_p_kw)
    VALUES (NEW.run_id, NEW.zone_id, 'WARN', 'MPC_FALLBACK_ACTIVATED', NEW.p_cmd_kw);
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_mpc_fallback_audit ON mpc_runs;

CREATE TRIGGER trg_mpc_fallback_audit
AFTER INSERT ON mpc_runs
FOR EACH ROW
WHEN (NEW.fallback_used = TRUE)
EXECUTE FUNCTION fn_mpc_fallback_audit();

-- Тригер 2: контроль меж комфорту та фіксація оновлення часової мітки зони
CREATE OR REPLACE FUNCTION fn_zone_comfort_guard()
RETURNS TRIGGER AS $$
BEGIN
    IF NEW.t_min_work_c + 0.50 > NEW.t_max_work_c THEN
        RAISE EXCEPTION 'Invalid comfort corridor: t_min (%) + 0.5 > t_max (%)',
            NEW.t_min_work_c, NEW.t_max_work_c;
    END IF;
    NEW.updated_at := NOW();
    IF (NEW.t_min_work_c IS DISTINCT FROM OLD.t_min_work_c)
       OR (NEW.t_max_work_c IS DISTINCT FROM OLD.t_max_work_c) THEN
        INSERT INTO safety_events (run_id, zone_id, severity, reason_code, fallback_p_kw)
        VALUES (NULL, NEW.zone_id, 'INFO', 'COMFORT_BOUNDS_UPDATED', NULL);
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_zone_comfort_guard ON thermal_zones;

CREATE TRIGGER trg_zone_comfort_guard
BEFORE UPDATE ON thermal_zones
FOR EACH ROW
EXECUTE FUNCTION fn_zone_comfort_guard();