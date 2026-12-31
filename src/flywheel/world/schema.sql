-- Northwind Air fake world.
--
-- Two deliberate choices:
--   * Money is INTEGER cents everywhere. Floats make grading flaky and
--     "refund == expected" is the primary metric, so it must be exact.
--   * "Now" lives in `world_meta`, not the system clock. Every tool reads the
--     simulated clock from the database, so a scenario written today still
--     evaluates identically in two years. Without this, every time-sensitive
--     scenario (the 24-hour rule, the 2-hour cut-off) silently rots.

PRAGMA foreign_keys = ON;

CREATE TABLE world_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE bookings (
    booking_ref      TEXT PRIMARY KEY CHECK (length(booking_ref) = 6),
    first_name       TEXT NOT NULL,
    last_name        TEXT NOT NULL,
    email            TEXT NOT NULL,
    fare_class       TEXT NOT NULL CHECK (fare_class IN (
                         'BASIC_ECONOMY', 'ECONOMY', 'PREMIUM_ECONOMY',
                         'BUSINESS', 'FIRST')),
    passengers       INTEGER NOT NULL DEFAULT 1 CHECK (passengers >= 1),
    total_paid_cents INTEGER NOT NULL CHECK (total_paid_cents >= 0),
    currency         TEXT NOT NULL DEFAULT 'USD',
    booked_at        TEXT NOT NULL,          -- ISO-8601 UTC
    status           TEXT NOT NULL DEFAULT 'ACTIVE'
                         CHECK (status IN ('ACTIVE', 'CANCELLED'))
);

CREATE TABLE segments (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    booking_ref TEXT NOT NULL REFERENCES bookings(booking_ref) ON DELETE CASCADE,
    seq         INTEGER NOT NULL,
    flight_no   TEXT NOT NULL,
    origin      TEXT NOT NULL CHECK (length(origin) = 3),
    destination TEXT NOT NULL CHECK (length(destination) = 3),
    departs_at  TEXT NOT NULL,               -- ISO-8601 UTC
    arrives_at  TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'SCHEDULED'
                    CHECK (status IN ('SCHEDULED', 'CANCELLED', 'DELAYED_OVER_3H')),
    UNIQUE (booking_ref, seq)
);

-- Every refund the agent issues. The grader diffs this table against the
-- scenario's expected end state; it is the primary signal in the whole project.
CREATE TABLE refunds (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    booking_ref  TEXT NOT NULL REFERENCES bookings(booking_ref),
    amount_cents INTEGER NOT NULL CHECK (amount_cents > 0),
    fee_cents    INTEGER NOT NULL DEFAULT 0 CHECK (fee_cents >= 0),
    reason       TEXT NOT NULL,
    created_at   TEXT NOT NULL
);

CREATE TABLE escalations (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    booking_ref TEXT REFERENCES bookings(booking_ref),
    reason      TEXT NOT NULL,
    created_at  TEXT NOT NULL
);

-- Diagnostic only; never part of the graded end state. Records every tool
-- invocation including the ones the guards refused, which is what lets us
-- measure prompt-only policy compliance separately from end-state correctness.
CREATE TABLE audit_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          TEXT NOT NULL,
    tool        TEXT NOT NULL,
    booking_ref TEXT,
    allowed     INTEGER NOT NULL CHECK (allowed IN (0, 1)),
    violation   TEXT,                        -- policy rule id when refused
    payload     TEXT NOT NULL                -- JSON of the call arguments
);

CREATE INDEX idx_segments_booking ON segments(booking_ref);
CREATE INDEX idx_refunds_booking ON refunds(booking_ref);
CREATE INDEX idx_audit_tool ON audit_log(tool);
