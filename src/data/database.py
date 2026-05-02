from influxdb_client import InfluxDBClient, Point
from influxdb_client.client.write_api import SYNCHRONOUS
from influxdb_client.client.query_api import QueryApi
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Dict, Optional
from loguru import logger

class MarketDatabase:
    """InfluxDB interface for storing and querying market data"""
    
    def __init__(self, config):
        self.config = config
        self.client = None
        self.write_api = None
        self.query_api = None
        self._connect()
    
    def _connect(self):
        """Establish connection to InfluxDB"""
        try:
            self.client = InfluxDBClient(
                url=self.config.INFLUXDB_URL,
                token=self.config.INFLUXDB_TOKEN,
                org=self.config.INFLUXDB_ORG
            )
            self.write_api = self.client.write_api(write_options=SYNCHRONOUS)
            self.query_api = self.client.query_api()
            logger.info("Connected to InfluxDB")
        except Exception as e:
            logger.error(f"Failed to connect to InfluxDB: {e}")
            raise
    
    def write_market_data(self, symbol: str, df: pd.DataFrame):
        """Write market data to InfluxDB"""
        points = []
        
        for idx, row in df.iterrows():
            point = Point("market_data") \
                .tag("symbol", symbol) \
                .tag("timeframe", self.config.PRIMARY_TIMEFRAME) \
                .field("open", float(row['open'])) \
                .field("high", float(row['high'])) \
                .field("low", float(row['low'])) \
                .field("close", float(row['close'])) \
                .field("volume", int(row.get('volume', 0))) \
                .time(idx)
            points.append(point)
        
        try:
            self.write_api.write(
                bucket=self.config.INFLUXDB_BUCKET,
                record=points
            )
            logger.info(f"Wrote {len(points)} points for {symbol}")
        except Exception as e:
            logger.error(f"Failed to write data: {e}")
    
    def read_market_data(self, symbol: str, start: datetime, 
                        end: datetime, timeframe: str = "15m") -> pd.DataFrame:
        """Read market data from InfluxDB"""
        query = f'''
        from(bucket: "{self.config.INFLUXDB_BUCKET}")
          |> range(start: {start.isoformat()}Z, stop: {end.isoformat()}Z)
          |> filter(fn: (r) => r._measurement == "market_data")
          |> filter(fn: (r) => r.symbol == "{symbol}")
          |> filter(fn: (r) => r.timeframe == "{timeframe}")
          |> pivot(rowKey: ["_time"], columnKey: ["_field"], valueColumn: "_value")
        '''
        
        try:
            result = self.query_api.query_data_frame(query)
            if not result.empty:
                result.set_index('_time', inplace=True)
                result.index = pd.to_datetime(result.index)
                return result
        except Exception as e:
            logger.error(f"Failed to read data: {e}")
        
        return pd.DataFrame()
    
    def write_prediction(self, symbol: str, prediction: Dict):
        """Write model predictions to database"""
        point = Point("predictions") \
            .tag("symbol", symbol) \
            .field("direction", prediction['direction']) \
            .field("confidence", prediction['confidence']) \
            .field("model_version", prediction.get('model_version', 'v1')) \
            .time(datetime.now())
        
        self.write_api.write(bucket=self.config.INFLUXDB_BUCKET, record=point)
    
    def write_trade(self, trade: Dict):
        """Write trade execution to database"""
        point = Point("trades") \
            .tag("symbol", trade['symbol']) \
            .tag("direction", trade['direction']) \
            .field("entry_price", trade['entry_price']) \
            .field("exit_price", trade.get('exit_price', 0)) \
            .field("size", trade['size']) \
            .field("pnl", trade.get('pnl', 0)) \
            .field("confidence", trade.get('confidence', 0)) \
            .time(datetime.now())
        
        self.write_api.write(bucket=self.config.INFLUXDB_BUCKET, record=point)
    
    def get_performance_metrics(self, days: int = 30) -> pd.DataFrame:
        """Get recent performance metrics"""
        start = datetime.now() - timedelta(days=days)
        query = f'''
        from(bucket: "{self.config.INFLUXDB_BUCKET}")
          |> range(start: {start.isoformat()}Z)
          |> filter(fn: (r) => r._measurement == "trades")
          |> filter(fn: (r) => r._field == "pnl")
          |> aggregateWindow(every: 1d, fn: sum)
        '''
        
        result = self.query_api.query_data_frame(query)
        return result
    
    def close(self):
        """Close database connection"""
        if self.client:
            self.client.close()
            logger.info("Database connection closed")