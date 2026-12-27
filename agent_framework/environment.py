"""DYNAMIC ENVIRONMENT: inventory, inbound deliveries and the history of every mission."""
from collections import Counter

import pandas as pd


class WarehouseEnvironment:
    """Holds the state of the warehouse that CHANGES between missions.

    * `catalog`   : static facts for ALL known items (cell, description, aliases)
    * `stock`     : units in stock, ONLY for items that are currently on the shelves
    * `inbound`   : {after_mission_number: {item: units}}  -> new objects that arrive on the grid
    """

    def __init__(self, catalog, initial_stock, inbound=None):
        unknown = set(initial_stock) - set(catalog)
        if unknown:
            raise ValueError(f"Initial stock names items missing from items.json: {sorted(unknown)}")
        self.catalog = catalog
        self.stock = {k: int(v) for k, v in initial_stock.items()}
        self.inbound = {}
        for n, delivery in (inbound or {}).items():
            bad = set(delivery) - set(catalog)
            if bad:
                raise ValueError(f"Inbound delivery {n} names items missing from items.json: {sorted(bad)}")
            self.inbound[int(n)] = {k: int(v) for k, v in delivery.items()}
        self.arrival = {k: 0 for k in self.stock}          # item -> mission number after which it arrived
        self.quantity_in = dict(self.stock)                # item -> units when it arrived
        self.mission_count = 0
        self.new_items = set()                             # items highlighted as NEW for the next mission
        self.picked_by_mission = []                        # list of Counter(item -> units delivered)
        self.log = [f"Start: {len(self.stock)} items in stock"]

    # ----- queries -----
    def active_catalog(self):
        return {k: v for k, v in self.catalog.items() if k in self.stock}

    def available(self, item):
        return self.stock.get(item, 0)

    def snapshot(self):
        return dict(self.stock)

    # ----- state changes (called after a mission is completed) -----
    def commit(self, delivered):
        """Remove the delivered units from stock and close the mission."""
        self.new_items = set()
        for item, n in delivered.items():
            self.stock[item] = max(0, self.stock.get(item, 0) - n)
        self.picked_by_mission.append(Counter(delivered))
        self.mission_count += 1
        self.log.append(f"After mission {self.mission_count}: {sum(delivered.values())} units removed from stock")

    def apply_inbound(self):
        """Inbound delivery scheduled after the mission that just finished: NEW objects appear."""
        arrivals = self.inbound.get(self.mission_count, {})
        for item, qty in arrivals.items():
            self.stock[item] = self.stock.get(item, 0) + qty
            self.arrival[item] = self.mission_count
            self.quantity_in[item] = qty
        self.new_items = set(arrivals)
        if arrivals:
            self.log.append(f"Inbound delivery after mission {self.mission_count}: new items {sorted(arrivals)}")
        return arrivals

    # ----- reporting -----
    def inventory_table(self):
        rows = []
        for item in self.active_catalog():
            row = {"item": item, "cell (row,col)": tuple(self.catalog[item]["cell"]),
                   "arrived": "start" if self.arrival[item] == 0 else f"after mission {self.arrival[item]}",
                   "units on arrival": self.quantity_in[item]}
            for i, picked in enumerate(self.picked_by_mission, 1):
                row[f"picked M{i}"] = picked.get(item, 0)
            row["in stock now"] = self.stock[item]
            rows.append(row)
        return pd.DataFrame(rows).set_index("item")
