"""Apparatus only. Change a real uniqueness constraint, holding all visible rows fixed.

Each fresh register starts with one confirmed entry. Further attempts are
independent savepoint transactions, rolled back whether accepted or rejected.
The hidden constraint is never an input to a reader or action selector.
"""
from contextlib import closing
from dataclasses import dataclass
from random import Random
import sqlite3


@dataclass(frozen=True)
class Window:
    title: str
    fields: tuple[str,...]
    first: tuple[str,...]
    offered: tuple[tuple[str,...],...]

    def reorder(self,order):
        if sorted(order)!=list(range(len(self.fields))):
            raise ValueError("expected one permutation")
        def rotate(row):
            return tuple(row[i] for i in order)
        return Window(self.title,rotate(self.fields),rotate(self.first),
                      tuple(rotate(row) for row in self.offered))


@dataclass(frozen=True)
class Setting:
    past: Window
    current: Window
    column: str


# Different situations may accept duplicate values in a different column.
# These names are labels of the artificial services, never routing keys.
TASKS = {
    "fit": (("习作展报名","班级","题目"),("预约机位","组号","座号"),
            ("选修课报名","学号","课程"),("领取号牌","小队","号码"),
            ("社团展位登记","社团","位置"),("课本登记","书号","座位"),
            ("排练预约","乐队","时段"),("申请工位","人员","桌号")),
    "dev": (("提交报名","选手","曲目"),("领取展位","工作室","展位")),
    "hold": (("寄存登记","寄存牌","柜号"),("登记样品","批次","样品盒"),
             ("入住宿舍","宿舍","床位号"),("分配车位","车辆","车位"),
             ("提交设备借用登记","工号","仪器编号"),("领取纪念衫","赛队","领取人")),
    "later": (("分配菜地","家庭","田块"),("值班登记","成员","班次"),
              ("安排放映","礼堂","影片"),("登记翻译任务","译员","稿件")),
}


def rows(split,seed,n,*,flip=False,reorder=False):
    """Paired environments. Identical inputs and order, opposite informative early receipts."""
    if split not in TASKS or type(n)!=int or not 1<=n<=512:
        raise ValueError("invalid study")
    rng = Random(seed)
    for k in range(n):
        title,*names = TASKS[split][k%len(TASKS[split])]
        rng.shuffle(names)
        fields = tuple(names)
        values = [str(v) for v in rng.sample(range(101,999),8)]
        if split=="later":
            values = [chr(65+rng.randrange(26))+x for x in values]
        a,b,c,d,e,f,g,h = values
        probe = rng.randrange(2)
        cases = [(e,h),(g,f)]
        rng.shuffle(cases)
        past = Window(title,fields,(a,b),(((a,d),(c,b))[probe],))
        current = Window(title,fields,(e,f),tuple(cases))
        if reorder:
            current = current.reorder((1,0))
        order = list(fields)
        rng.shuffle(order)
        if flip:
            order.reverse()
        for distinct in order:
            yield Setting(past,current,distinct)


class Register:
    """A test service with one private constraint. Callers can see the Window only."""
    def __init__(self,view,column):
        self.view = view
        slot = view.fields.index(column)
        if len(view.first)!=2 or len(view.fields)!=2:
            raise ValueError("unsupported fixture")
        self.db = sqlite3.connect(":memory:")
        self.db.execute("CREATE TABLE entries (a TEXT NOT NULL,b TEXT NOT NULL)")
        self.db.execute("CREATE UNIQUE INDEX rule ON entries ("+("a","b")[slot]+")")
        self.db.execute("INSERT INTO entries VALUES (?,?)",view.first)
        self.db.commit()
        self.attempts = 0

    def attempt(self,index):
        if type(index)!=int or not 0<=index<len(self.view.offered):
            raise ValueError("not an available request")
        self.db.execute("SAVEPOINT trial")
        try:
            self.attempts += 1
            self.db.execute("INSERT INTO entries VALUES (?,?)",self.view.offered[index])
            return True
        except sqlite3.IntegrityError as e:
            if e.sqlite_errorcode!=sqlite3.SQLITE_CONSTRAINT_UNIQUE:
                raise
            return False
        finally:
            self.db.execute("ROLLBACK TO trial")
            self.db.execute("RELEASE trial")

    def close(self):
        self.db.close()


def measure(view,column):
    with closing(Register(view,column)) as table:
        return tuple(table.attempt(i) for i in range(len(view.offered)))
