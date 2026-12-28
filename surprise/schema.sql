PRAGMA foreign_keys=ON;
PRAGMA user_version=5;
CREATE TABLE pages(
  key TEXT PRIMARY KEY, path TEXT NOT NULL, sha TEXT NOT NULL, source TEXT NOT NULL,
  observed TEXT NOT NULL, vintage TEXT NOT NULL, url TEXT NOT NULL, query TEXT NOT NULL
) STRICT;
CREATE TABLE facts(
  source TEXT NOT NULL REFERENCES pages(key), offset INTEGER NOT NULL, code TEXT NOT NULL,
  name TEXT NOT NULL, kind TEXT NOT NULL CHECK(kind IN ('forecast','flash','actual')),
  period TEXT NOT NULL, date TEXT NOT NULL, updated TEXT, vendor_time TEXT, available TEXT,
  low INTEGER, high INTEGER, revenue INTEGER, version TEXT NOT NULL,
  PRIMARY KEY(source,offset), CHECK(available IS NULL OR (
    low IS NOT NULL AND high IS NOT NULL AND low<=high AND available>=date
    AND (kind='forecast' OR (updated IS NOT NULL AND vendor_time IS NOT NULL
    AND available>=updated AND available>=substr(vendor_time,1,10)))))
) STRICT;
CREATE INDEX facts_history ON facts(code,kind,period,available,date);
CREATE INDEX facts_sources ON facts(version);
CREATE TABLE filing_versions(
  source TEXT NOT NULL REFERENCES pages(key), offset INTEGER NOT NULL,
  id TEXT NOT NULL, code TEXT NOT NULL, name TEXT NOT NULL, title TEXT NOT NULL,
  date TEXT NOT NULL, period TEXT, kind TEXT NOT NULL, url TEXT NOT NULL, version TEXT NOT NULL,
  published_at TEXT CHECK(published_at IS NULL), PRIMARY KEY(source,offset)
) STRICT;
CREATE INDEX release_date ON filing_versions(code,period,date,kind);
CREATE INDEX release_version ON filing_versions(id,version);
-- The source is a retrospective feed. Later captured replacements become visible no earlier
-- than their local capture day. A repeat observation of identical content creates no revision.
CREATE VIEW fact_history AS
WITH seen AS (
 SELECT f.*,p.observed,row_number() OVER (PARTITION BY f.code,f.kind,f.period ORDER BY p.observed,f.source,f.offset) seq,
 lag(f.version) OVER (PARTITION BY f.code,f.kind,f.period ORDER BY p.observed,f.source,f.offset) prior
 FROM facts f JOIN pages p ON p.key=f.source
)
SELECT *,CASE WHEN seq=1 THEN available ELSE max(available,substr(observed,1,10)) END known_day
FROM seen WHERE prior IS NULL OR prior<>version;
CREATE VIEW financial AS SELECT * FROM fact_history WHERE seq=1;
CREATE VIEW announcement_history AS
WITH seen AS (
 SELECT f.*,p.observed,row_number() OVER (PARTITION BY f.id ORDER BY p.observed,f.source,f.offset) seq,
 lag(f.version) OVER (PARTITION BY f.id ORDER BY p.observed,f.source,f.offset) prior
 FROM filing_versions f JOIN pages p ON p.key=f.source
)
SELECT *,CASE WHEN seq=1 THEN date ELSE max(date,substr(observed,1,10)) END known_day
FROM seen WHERE prior IS NULL OR prior<>version;
CREATE VIEW filings AS SELECT * FROM announcement_history WHERE seq=1;
CREATE TABLE revisions(
  original_id TEXT NOT NULL, replacement_id TEXT NOT NULL, effective_day TEXT NOT NULL,
  reason TEXT NOT NULL, PRIMARY KEY(original_id,replacement_id)
) STRICT;
CREATE TABLE documents(
  id TEXT PRIMARY KEY, file TEXT NOT NULL, sha TEXT NOT NULL, observed TEXT NOT NULL,
  pages INTEGER NOT NULL, parsed INTEGER NOT NULL, body TEXT NOT NULL, state TEXT NOT NULL,
  low INTEGER, high INTEGER, unit TEXT, evidence TEXT, text_sha TEXT NOT NULL,
  CHECK(state!='双源相符' OR (low IS NOT NULL AND high IS NOT NULL AND low<=high))
) STRICT;
CREATE INDEX pdf_state ON documents(state);
-- A separate, ex-post verification source. Never a model feature.
CREATE TABLE annual_summaries(
  id TEXT PRIMARY KEY, code TEXT NOT NULL, period TEXT NOT NULL,
  source TEXT NOT NULL REFERENCES pages(key), offset INTEGER NOT NULL,
  date TEXT NOT NULL, title TEXT NOT NULL, url TEXT NOT NULL,
  file TEXT, sha TEXT, observed TEXT,
  page INTEGER, fragment TEXT, amount TEXT, unit TEXT, profit INTEGER, radius INTEGER,
  standard TEXT,
  feed_day TEXT, feed_profit INTEGER, state TEXT NOT NULL,
  CHECK(period<date),
  UNIQUE(code,period),
  CHECK(profit IS NULL OR (page>0 AND sha IS NOT NULL AND radius>=0)),
  CHECK(state!='金额相同' OR (feed_day=date AND feed_profit=profit AND profit IS NOT NULL))
) STRICT;
CREATE TABLE analyst_reports(
  event_id TEXT NOT NULL, report_id TEXT NOT NULL, source TEXT NOT NULL REFERENCES pages(key),
  offset INTEGER NOT NULL, code TEXT NOT NULL, period TEXT NOT NULL, firm TEXT NOT NULL,
  firm_id TEXT NOT NULL, published TEXT NOT NULL, url TEXT NOT NULL, selected INTEGER NOT NULL,
  sha TEXT, observed TEXT, page INTEGER, method TEXT, amount TEXT, unit TEXT, reason TEXT,
  profit INTEGER, PRIMARY KEY(event_id,report_id),
  CHECK(profit IS NULL OR (selected=1 AND reason IS NULL AND page>0 AND sha IS NOT NULL))
) STRICT;
CREATE UNIQUE INDEX selected_firm ON analyst_reports(event_id,firm_id) WHERE selected=1;
CREATE TABLE extractions(
  id TEXT NOT NULL REFERENCES documents(id), provider TEXT NOT NULL, model TEXT NOT NULL,
  receipt TEXT NOT NULL, inputs TEXT NOT NULL, observed TEXT NOT NULL, code TEXT, kind TEXT,
  period TEXT, low INTEGER, high INTEGER, unit TEXT, sorted INTEGER NOT NULL, accepted INTEGER NOT NULL,
  quote TEXT, page INTEGER, problem TEXT, PRIMARY KEY(id,provider,model),
  CHECK(accepted=0 OR (kind='forecast' AND low IS NOT NULL AND high IS NOT NULL AND low<=high))
) STRICT;
CREATE TABLE events(
  key TEXT PRIMARY KEY, mode TEXT NOT NULL, id TEXT, code TEXT NOT NULL, name TEXT NOT NULL,
  period TEXT NOT NULL, date TEXT NOT NULL, cutoff TEXT NOT NULL, member INTEGER NOT NULL,
  expected INTEGER, low INTEGER, high INTEGER, threshold INTEGER, direction TEXT NOT NULL,
  eligible INTEGER NOT NULL, explanation TEXT, details TEXT NOT NULL,
  trading_allowed INTEGER NOT NULL DEFAULT 0 CHECK(trading_allowed=0),
  CHECK(eligible=0 OR (cutoff<date AND low IS NOT NULL AND high IS NOT NULL AND low<=high AND expected IS NOT NULL))
) STRICT;
CREATE INDEX event_scope ON events(mode,code,date,direction);
CREATE TABLE outcomes(
  event_key TEXT NOT NULL REFERENCES events(key), horizon INTEGER NOT NULL,
  entry TEXT, exit TEXT, stock REAL, market REAL, excess REAL, reason TEXT,
  PRIMARY KEY(event_key,horizon),
  CHECK(excess IS NULL OR (entry<exit AND stock IS NOT NULL AND market IS NOT NULL AND reason IS NULL))
) STRICT;

CREATE TABLE predictions(
 code TEXT NOT NULL, period TEXT NOT NULL, cut TEXT NOT NULL, train_cutoff TEXT NOT NULL,
 train_n INTEGER NOT NULL, last_label TEXT NOT NULL, latest_data TEXT NOT NULL,
 recent_period TEXT NOT NULL, base_period TEXT NOT NULL, n_history INTEGER NOT NULL,
 base INTEGER NOT NULL, scale INTEGER NOT NULL, estimate INTEGER NOT NULL, actual INTEGER, label_day TEXT,
 PRIMARY KEY(code,period), CHECK(last_label<=train_cutoff AND train_cutoff<cut AND latest_data<cut AND base_period<period)
) STRICT;

-- Labels are joined only after the expectation and the post-announcement windows are complete.
CREATE TABLE settlements(
  event_key TEXT PRIMARY KEY REFERENCES events(key), source TEXT NOT NULL, offset INTEGER NOT NULL,
  date TEXT NOT NULL, available TEXT NOT NULL, actual INTEGER NOT NULL,
  within_range INTEGER NOT NULL CHECK(within_range IN (0,1)),
  direction TEXT NOT NULL CHECK(direction IN ('above','below','inside')),
  FOREIGN KEY(source,offset) REFERENCES facts(source,offset),
  CHECK(available>=date)
) STRICT;

-- A frozen, genuinely pending set, kept separate from all reconstructed historical predictions.
CREATE TABLE forward_book(
  code TEXT NOT NULL, period TEXT NOT NULL, sealed TEXT NOT NULL, seal_sha TEXT NOT NULL,
  cut TEXT NOT NULL, base_period TEXT NOT NULL, base INTEGER NOT NULL, estimate INTEGER NOT NULL,
  band INTEGER NOT NULL, last_label TEXT NOT NULL, latest_data TEXT NOT NULL, train_n INTEGER NOT NULL,
  result_day TEXT, actual INTEGER, direction TEXT, state TEXT NOT NULL,
  PRIMARY KEY(code,period),
  CHECK(last_label<cut AND latest_data<cut AND cut<=substr(sealed,1,10) AND base_period<period),
  CHECK((actual IS NULL AND direction IS NULL AND result_day IS NULL) OR
      (actual IS NOT NULL AND result_day>substr(sealed,1,10) AND direction IN ('above','below','inside')))
) STRICT;

-- One first public update per sealed forecast. Exclusions are kept as well.
CREATE TABLE forward_updates(
  code TEXT NOT NULL, period TEXT NOT NULL, id TEXT, date TEXT NOT NULL,
  kind TEXT NOT NULL, known_day TEXT NOT NULL, low INTEGER, high INTEGER,
  direction TEXT NOT NULL, reason TEXT, revision_on TEXT,
  PRIMARY KEY(code,period),
  FOREIGN KEY(code,period) REFERENCES forward_book(code,period),
  CHECK(known_day>=date AND (revision_on IS NULL OR revision_on>=date)),
  CHECK((reason IS NOT NULL AND direction='unknown' AND low IS NULL AND high IS NULL)
    OR (reason IS NULL AND direction IN ('above','below','inside','mixed') AND
      id IS NOT NULL AND low IS NOT NULL AND high IS NOT NULL AND low<=high))
) STRICT;

-- Read-only annotations from the last completed phase 3 and 4 week before disclosure.
CREATE TABLE event_context(
  event_key TEXT PRIMARY KEY REFERENCES events(key), signal TEXT NOT NULL, state TEXT NOT NULL,
  industry_date TEXT NOT NULL, industry TEXT, industry_rank INTEGER, ranked INTEGER NOT NULL,
  CHECK(industry_date<signal AND (industry_rank IS NULL OR industry_rank BETWEEN 1 AND ranked))
) STRICT;

-- Excerpts are for reading only. They are attached after all decisions and returns.
CREATE TABLE driver_evidence(
  id TEXT NOT NULL REFERENCES documents(id), tag TEXT NOT NULL,
  page INTEGER NOT NULL CHECK(page>0), quote TEXT NOT NULL CHECK(length(quote) BETWEEN 8 AND 52),
  origin TEXT NOT NULL, observed TEXT NOT NULL, receipt TEXT NOT NULL,
  PRIMARY KEY(id,tag,page,quote)
) STRICT;
