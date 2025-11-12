import pandas as pd
import numpy as np
import uuid
from datetime import datetime, timedelta
from faker import Faker
fake = Faker()

# config
NUM_SITES = 10
CONNECTORS_PER_SITE = 4
NUM_VEHICLES = 200
HOURS_HISTORY = 48
NOW = datetime.utcnow()

# 1) site_meta
sites = []
for i in range(NUM_SITES):
    site_id = f"SITE_{100+i}"
    sites.append({
        "siteId": site_id,
        "capacity_kW": int(np.random.choice([100, 150, 200, 250])),
        "connectors_count": CONNECTORS_PER_SITE,
        "contracted_peak_kW": int(np.random.choice([80, 120, 160])),
        "region": np.random.choice(["North","South","East","West"]),
        "geo_lat": 31 + np.random.rand(),
        "geo_lon": 121 + np.random.rand()
    })
df_site = pd.DataFrame(sites)
df_site.to_csv("site_meta.csv", index=False)

# helper lists
connectors = []
for s in df_site.siteId:
    for c in range(1, CONNECTORS_PER_SITE+1):
        connectors.append({"siteId": s, "connectorId": f"{s}_C{c}"})
df_conn = pd.DataFrame(connectors)

# 2) sessions (simulate sessions over past HOURS_HISTORY)
sessions = []
vehicle_ids = [f"VEH_{1000+i}" for i in range(NUM_VEHICLES)]
for t in pd.date_range(NOW - timedelta(hours=HOURS_HISTORY), periods=HOURS_HISTORY*4, freq="15min"):
    # randomly create some sessions
    for _ in range(np.random.poisson(3)):  # avg 3 new events per 15min
        site = df_site.sample(1).iloc[0]
        conn = df_conn[df_conn.siteId==site.siteId].sample(1).iloc[0]
        start = t + timedelta(seconds=np.random.randint(0,900))
        duration_min = int(np.random.exponential(30)) + 10
        end = start + timedelta(minutes=duration_min)
        energy = round(duration_min * np.random.uniform(6,12) / 60.0, 3)  # approximate kWh given power
        sessions.append({
            "sessionId": str(uuid.uuid4()),
            "vehicleId": np.random.choice(vehicle_ids),
            "siteId": site.siteId,
            "stationId": f"{site.siteId}_ST",
            "connectorId": conn.connectorId,
            "startTime": start.isoformat(),
            "endTime": end.isoformat(),
            "energy_kwh": energy,
            "status": np.random.choice(["completed","charging"], p=[0.7,0.3]),
            "wait_start": (start - timedelta(minutes=np.random.randint(0,10))).isoformat(),
            "wait_end": start.isoformat()
        })
df_sessions = pd.DataFrame(sessions)
df_sessions.to_csv("sessions.csv", index=False)

# 3) telemetry (sample a few telemetry points per 15min)
telemetry = []
for t in pd.date_range(NOW - timedelta(hours=HOURS_HISTORY), periods=HOURS_HISTORY*4, freq="15min"):
    for _ in range(np.random.poisson(6)):
        site = df_site.sample(1).iloc[0]
        conn = df_conn[df_conn.siteId==site.siteId].sample(1).iloc[0]
        telemetry.append({
            "timestamp": t.isoformat(),
            "siteId": site.siteId,
            "connectorId": conn.connectorId,
            "vehicleId": np.random.choice(vehicle_ids),
            "soc": round(np.random.uniform(10,95),1),
            "soh": round(np.random.uniform(0.85,0.99),3),
            "batteryTempC": round(np.random.uniform(15,40),1),
            "power_kW": round(np.random.uniform(-5,50),2),
            "gps_lat": site.geo_lat + np.random.normal(0,0.001),
            "gps_lon": site.geo_lon + np.random.normal(0,0.001)
        })
df_telemetry = pd.DataFrame(telemetry)
df_telemetry.to_csv("telemetry.csv", index=False)

# 4) ocpp_events (faults etc.)
events = []
for t in pd.date_range(NOW - timedelta(hours=HOURS_HISTORY), periods=HOURS_HISTORY*12, freq="5min"):
    # some random noise events
    for _ in range(np.random.poisson(2)):
        site = df_site.sample(1).iloc[0]
        conn = df_conn[df_conn.siteId==site.siteId].sample(1).iloc[0]
        etype = np.random.choice(["StatusNotification","StartTransaction","StopTransaction","Fault"], p=[0.6,0.15,0.15,0.1])
        events.append({
            "timestamp": t.isoformat(),
            "siteId": site.siteId,
            "stationId": f"{site.siteId}_ST",
            "connectorId": conn.connectorId,
            "eventType": etype,
            "faultCode": np.random.choice([None,"GFCI","OVERTEMP","COMM_ERROR"], p=[0.9,0.03,0.03,0.04])
        })
df_ocpp = pd.DataFrame(events)
df_ocpp.to_csv("ocpp_events.csv", index=False)

# 5) predictions (mock model outputs for next 24 hours in 15-min bins)
preds = []
for site in df_site.siteId:
    for t in pd.date_range(NOW, NOW + timedelta(hours=24), freq="15min"):
        base = np.random.uniform(20, 150)
        p50 = base + 10*np.sin((t.hour/24.0)*2*np.pi) + np.random.normal(0,5)
        p90 = p50 * (1 + np.random.uniform(0.15,0.4))
        preds.append({
            "timestamp": t.isoformat(),
            "siteId": site,
            "forecast_p10": round(p50*0.8,2),
            "forecast_p50": round(p50,2),
            "forecast_p90": round(p90,2),
            "overload_score": round(min(1.0, p90 / (df_site[df_site.siteId == site].capacity_kW.values[0])), 3),
            "connectorId": None,
            "connector_failure_prob": round(np.random.uniform(0,0.2),3),
            "price_recommendation": None,
            "model_version": "v0.1"
        })
df_preds = pd.DataFrame(preds)
df_preds.to_csv("predictions.csv", index=False)

# 6) kpi_timeseries aggregated 15-min bins (optional)
kpis = []
for site in df_site.siteId:
    for t in pd.date_range(NOW - timedelta(hours=HOURS_HISTORY), periods=HOURS_HISTORY*4, freq="15min"):
        energy = round(np.random.uniform(0,20),3)
        net_power = round(np.random.uniform(0,150),2)
        util = round(np.random.uniform(0,100),2)
        kpis.append({
            "timestamp_bin15": t.isoformat(),
            "siteId": site,
            "energy_kwh": energy,
            "net_power_kw": net_power,
            "utilization_pct": util,
            "session_success_rate": round(np.random.uniform(0.95,0.999),3)
        })
df_kpi = pd.DataFrame(kpis)
df_kpi.to_csv("kpi_timeseries.csv", index=False)

print("Generated CSVs: sessions.csv, telemetry.csv, ocpp_events.csv, site_meta.csv, predictions.csv, kpi_timeseries.csv")
