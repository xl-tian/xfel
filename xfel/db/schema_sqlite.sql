-- SQLite-compatible translation of the cctbx.xfel MySQL schema.
-- Used for local development and tests; production uses schema.sql with MySQL.
-- Column types and constraints are preserved; MySQL-isms (ENGINE, TINYINT)
-- are replaced with SQLite equivalents.

PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS run (
    id   INTEGER PRIMARY KEY AUTOINCREMENT,
    run  TEXT    NOT NULL UNIQUE,
    path TEXT
);

CREATE TABLE IF NOT EXISTS rungroup (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    active                  INTEGER NOT NULL,
    open                    INTEGER NOT NULL DEFAULT 0,
    config_str              TEXT,
    extra_phil_str          TEXT,
    extra_format_str        TEXT,
    format                  TEXT,
    detector_address        TEXT,
    detz_parameter          REAL,
    beamx                   REAL,
    beamy                   REAL,
    binning                 INTEGER,
    energy                  REAL,
    wavelength_offset       REAL,
    untrusted_pixel_mask_path TEXT,
    dark_avg_path           TEXT,
    dark_stddev_path        TEXT,
    gain_map_path           TEXT,
    gain_mask_level         REAL,
    calib_dir               TEXT,
    two_theta_low           REAL,
    two_theta_high          REAL,
    spectrum_eV_per_pixel   REAL,
    spectrum_eV_offset      REAL,
    comment                 TEXT
);

CREATE TABLE IF NOT EXISTS trial (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    trial             INTEGER NOT NULL UNIQUE,
    active            INTEGER NOT NULL DEFAULT 0,
    target_phil_str   TEXT,
    process_percent   INTEGER,
    comment           TEXT,
    d_min             REAL
);

CREATE TABLE IF NOT EXISTS tag (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    name    TEXT NOT NULL UNIQUE,
    comment TEXT
);

CREATE TABLE IF NOT EXISTS run_tag (
    run_id INTEGER NOT NULL REFERENCES run(id),
    tag_id INTEGER NOT NULL REFERENCES tag(id),
    PRIMARY KEY (run_id, tag_id)
);

CREATE TABLE IF NOT EXISTS trial_rungroup (
    trial_id    INTEGER NOT NULL REFERENCES trial(id),
    rungroup_id INTEGER NOT NULL REFERENCES rungroup(id),
    PRIMARY KEY (trial_id, rungroup_id)
);

CREATE TABLE IF NOT EXISTS rungroup_run (
    rungroup_id INTEGER NOT NULL REFERENCES rungroup(id),
    run_id      INTEGER NOT NULL REFERENCES run(id),
    PRIMARY KEY (rungroup_id, run_id)
);

CREATE TABLE IF NOT EXISTS isoform (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    name     TEXT    NOT NULL,
    trial_id INTEGER NOT NULL REFERENCES trial(id)
);

CREATE TABLE IF NOT EXISTS cell (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    cell_a       REAL NOT NULL,
    cell_b       REAL NOT NULL,
    cell_c       REAL NOT NULL,
    cell_alpha   REAL NOT NULL,
    cell_beta    REAL NOT NULL,
    cell_gamma   REAL NOT NULL,
    lookup_symbol TEXT NOT NULL,
    isoform_id   INTEGER REFERENCES isoform(id),
    trial_id     INTEGER REFERENCES trial(id)
);

CREATE TABLE IF NOT EXISTS bin (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    number    INTEGER,
    d_min     REAL,
    d_max     REAL,
    total_hkl INTEGER,
    cell_id   INTEGER NOT NULL REFERENCES cell(id)
);

CREATE TABLE IF NOT EXISTS crystal (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    ori_1 REAL, ori_2 REAL, ori_3 REAL,
    ori_4 REAL, ori_5 REAL, ori_6 REAL,
    ori_7 REAL, ori_8 REAL, ori_9 REAL,
    mosaic_block_rotation   REAL,
    mosaic_block_size       REAL,
    ewald_proximal_volume   REAL,
    cell_id INTEGER NOT NULL REFERENCES cell(id)
);

CREATE TABLE IF NOT EXISTS cell_bin (
    bin_id      INTEGER NOT NULL REFERENCES bin(id),
    crystal_id  INTEGER NOT NULL REFERENCES crystal(id),
    count       INTEGER NOT NULL,
    avg_intensity REAL,
    avg_sigma     REAL,
    avg_i_sigi    REAL,
    PRIMARY KEY (bin_id, crystal_id)
);

CREATE TABLE IF NOT EXISTS beam (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    direction_1 REAL NOT NULL,
    direction_2 REAL NOT NULL,
    direction_3 REAL NOT NULL,
    wavelength  REAL NOT NULL,
    attenuation REAL
);

CREATE TABLE IF NOT EXISTS detector (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    metrology TEXT,
    distance  REAL
);

CREATE TABLE IF NOT EXISTS imageset (
    id INTEGER PRIMARY KEY AUTOINCREMENT
);

CREATE TABLE IF NOT EXISTS event (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    current_time TEXT NOT NULL DEFAULT (datetime('now')),
    timestamp    TEXT NOT NULL,
    run_id       INTEGER NOT NULL REFERENCES run(id),
    trial_id     INTEGER NOT NULL REFERENCES trial(id),
    rungroup_id  INTEGER NOT NULL REFERENCES rungroup(id),
    n_strong     INTEGER NOT NULL,
    two_theta_low  REAL,
    two_theta_high REAL
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_event_run ON event(id, run_id);
CREATE INDEX IF NOT EXISTS idx_event_trial ON event(trial_id);
CREATE INDEX IF NOT EXISTS idx_event_rungroup ON event(rungroup_id);

CREATE TABLE IF NOT EXISTS imageset_event (
    imageset_id  INTEGER NOT NULL REFERENCES imageset(id),
    event_id     INTEGER NOT NULL,
    event_run_id INTEGER NOT NULL,
    PRIMARY KEY (imageset_id, event_id, event_run_id),
    FOREIGN KEY (event_id, event_run_id) REFERENCES event(id, run_id)
);

CREATE TABLE IF NOT EXISTS experiment (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    beam_id      INTEGER NOT NULL REFERENCES beam(id),
    imageset_id  INTEGER NOT NULL REFERENCES imageset(id),
    detector_id  INTEGER NOT NULL REFERENCES detector(id),
    crystal_id   INTEGER,
    crystal_cell_id INTEGER
);

CREATE TABLE IF NOT EXISTS task (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    type       TEXT    NOT NULL,
    trial_id   INTEGER REFERENCES trial(id),
    parameters TEXT
);

CREATE TABLE IF NOT EXISTS dataset (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    name         TEXT NOT NULL UNIQUE,
    active       INTEGER NOT NULL DEFAULT 0,
    comment      TEXT,
    tag_operator TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS job (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    status        TEXT,
    submission_id TEXT,
    run_id        INTEGER REFERENCES run(id),
    rungroup_id   INTEGER REFERENCES rungroup(id),
    trial_id      INTEGER REFERENCES trial(id),
    task_id       INTEGER REFERENCES task(id),
    dataset_id    INTEGER REFERENCES dataset(id)
);

CREATE TABLE IF NOT EXISTS dataset_version (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id INTEGER NOT NULL REFERENCES dataset(id),
    version    INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS dataset_version_job (
    dataset_version_id INTEGER NOT NULL REFERENCES dataset_version(id),
    job_id             INTEGER NOT NULL REFERENCES job(id),
    PRIMARY KEY (dataset_version_id, job_id)
);

CREATE TABLE IF NOT EXISTS dataset_task (
    dataset_id INTEGER NOT NULL REFERENCES dataset(id),
    task_id    INTEGER NOT NULL REFERENCES task(id),
    PRIMARY KEY (dataset_id, task_id)
);

CREATE TABLE IF NOT EXISTS dataset_tag (
    dataset_id INTEGER NOT NULL REFERENCES dataset(id),
    tag_id     INTEGER NOT NULL REFERENCES tag(id),
    PRIMARY KEY (dataset_id, tag_id)
);
