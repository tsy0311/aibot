import asyncio
from typing import Dict, Optional
from loguru import logger
import aiohttp

class ExecutionAgent:
    """Handles trade execution with broker APIs"""
    
    def __init__(self, config):
        self.config = config
        self.positions = {}
        self.order_history = []
        
    async def execute_trade(self, signal: Dict) -> Dict:
        """Execute a trade based on signal"""
        try:
            # Prepare order
            order = {
                'symbol': signal['symbol'],
                'side': signal['direction'].upper(),
                'type': 'MARKET',
                'units': int(signal['size'] * 100000),  # Standard lot size
                'stopLossOnFill': {
                    'price': str(round(signal.get('stop_loss', 0), 5)),
                    'timeInForce': 'GTC'
                },
                'takeProfitOnFill': {
                    'price': str(round(signal.get('take_profit', 0), 5)),
                    'timeInForce': 'GTC'
                }
            }
            
            # Execute via OANDA API
            async with aiohttp.ClientSession() as session:
                url = f"{self.config.oanda_base_url}/accounts/{self.config.BROKER_ACCOUNT_ID}/orders"
                headers = {
                    "Authorization": f"Bearer {self.config.BROKER_API_KEY}",
                    "Content-Type": "application/json"
                }
                
                async with session.post(url, json={'order': order}, headers=headers) as resp:
                    if resp.status == 201:
                        result = await resp.json()
                        logger.info(f"Trade executed: {order['side']} {order['units']} {order['symbol']}")
                        return {'success': True, 'order_id': result.get('orderFillTransaction', {}).get('id')}
                    else:
                        error = await resp.text()
                        logger.error(f"Execution failed: {error}")
                        return {'success': False, 'error': error}
                        
        except Exception as e:
            logger.error(f"Trade execution error: {e}")
            return {'success': False, 'error': str(e)}
    
    async def close_position(self, symbol: str) -> Dict:
        """Close an existing position"""
        try:
            async with aiohttp.ClientSession() as session:
                url = f"{self.config.oanda_base_url}/accounts/{self.config.BROKER_ACCOUNT_ID}/positions/{symbol}/close"
                headers = {
                    "Authorization": f"Bearer {self.config.BROKER_API_KEY}",
                    "Content-Type": "application/json"
                }
                
                async with session.put(url, json={'longUnits': 'ALL'}, headers=headers) as resp:
                    if resp.status == 200:
                        result = await resp.json()
                        logger.info(f"Position closed: {symbol}")
                        return {'success': True, 'result': result}
                    else:
                        return {'success': False, 'error': await resp.text()}
                        
        except Exception as e:
            logger.error(f"Close position error: {e}")
            return {'success': False, 'error': str(e)}