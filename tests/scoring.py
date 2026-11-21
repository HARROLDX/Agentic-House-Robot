"""A valid cycle and four cases where a peak-only drawer score would mislead."""
import numpy as np
from scripts.evaluate import drawer_endpoints
t=np.arange(0,5.1,.1)
rail=np.where((t>=1)&(t<=3),.25,0.)
actions=[dict(command={"skill":op+"_drawer"},result={"operation":op},ok=True,sim_start=s,sim_end=e)
         for op,s,e in [("open",0,2.5),("close",3,4.9)]]
assert drawer_endpoints(t,rail,actions)==(True,True)
assert drawer_endpoints(t,np.where(t==2.5,.25,0),actions)==(False,False)
assert drawer_endpoints(t,np.where(t<1.4,rail,0.),actions)==(False,False)
assert drawer_endpoints(t,rail,[actions[1],actions[0]])==(True,False)
assert drawer_endpoints(t,rail,[{**actions[0],"ok":False},actions[1]])==(False,False)
print("Five independent rail endpoint checks passed")
