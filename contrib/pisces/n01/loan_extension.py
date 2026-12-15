"""A continuation of the local lending exercise. This module is the test apparatus.

Only facts actually shown by the test service, and a receipt after execution,
are supplied to the active learner. A savepoint makes enquiries reversible.
"""
import sqlite3
from .conjecture import Problem


class Renewal:
    def __init__(self):
        self.db = sqlite3.connect(":memory:")
        self.db.executescript("""
            CREATE TABLE loans (book INTEGER PRIMARY KEY,card TEXT NOT NULL,
                                requests INTEGER NOT NULL, desk TEXT, renewals INTEGER DEFAULT 0);
        """)
        self.problem = Problem("在借阅平台为不同图书续借。短期内制度不变，给出实际登记。",
                               "提交一次续借申请",("申请证号","在借证号","他人预约","分馆"))
        self.attempts = 0

    def insert(self,group):
        start = self.db.execute("SELECT COALESCE(MAX(book),0) FROM loans").fetchone()[0]
        handles = []
        for i,(who,holder,held,desk) in enumerate(group,start+1):
            self.db.execute("INSERT INTO loans VALUES (?,?,?,?,0)",(i,holder,int(held),desk))
            handles.append((i,who))
        self.db.commit()
        return handles

    def show(self,handle):
        item,who = handle
        holder,held,desk = self.db.execute("SELECT card,requests,desk FROM loans WHERE book=?",(item,)).fetchone()
        return who,holder,"有" if held else "无",desk

    def attempt(self,handle):
        item,who = handle
        self.db.execute("SAVEPOINT application")
        try:
            self.attempts += 1
            outcome = self.db.execute("UPDATE loans SET renewals=renewals+1 WHERE book=? AND card=? AND requests=0",
                                      (item,who))
            return outcome.rowcount==1
        finally:
            self.db.execute("ROLLBACK TO application")
            self.db.execute("RELEASE application")

    def initial(self):
        initial = self.insert([("201","201",False,"东馆"),("305","306",True,"南馆"),
                               ("408","408",False,"南馆")])
        possible = self.insert([("503","503",True,"东馆"),("605","608",False,"南馆"),
                                ("721","721",False,"南馆"),("819","803",True,"东馆")])
        return initial,possible

    def close(self):
        self.db.close()
