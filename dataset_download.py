
from roboflow import Roboflow
rf = Roboflow(api_key="MEZY3PqHVKjfjeVbwDP5")
project = rf.workspace("university-project-yi5xg").project("eaf_hotheel-ovjxk")
version = project.version(2)
dataset = version.download("coco")
                