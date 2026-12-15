"""Helper functions reading and writing *mek* (moveck) data stores."""
import numpy as np
import pyCGM2
LOGGER = pyCGM2.LOGGER

from pyCGM2.Mek.mek import mekTools
import yaml

def setDictToYamlAttribute(ds, dictIn, groupname,label): #"flow-userSettings"
    """Store a dictionary as a YAML-formatted attribute of a group.

    Args:
        ds: moveck data store.
        dictIn (dict): Dictionary to store.
        groupname (str): Path of the group.
        label (str): Attribute name (e.g. ``"flow-userSettings"``).
    """
    content = yaml.dump(dictIn, allow_unicode=True)
    group = ds.root().retrieve_group(groupname)
    group.create_attribute(label, content)


def readYamlAttribute(ds, groupname,label):
    """Read a YAML-formatted attribute of a group.

    Args:
        ds: moveck data store.
        groupname (str): Path of the group.
        label (str): Attribute name.

    Returns:
        dict: The decoded attribute.
    """
    group = ds.root().retrieve_group(groupname)
    settingRaw = group.retrieve_attribute(label).read()
    settings_dict = yaml.safe_load(settingRaw)
    return settings_dict



def gatherCycles(data_group,label):
    """Gather all cycle datasets of a label found in a group (searched recursively).

    Args:
        data_group: moveck group.
        label (str): Label of the variable (the dataset path must contain the label and ``Cycle``).

    Returns:
        Tuple[np.ndarray, List[dict]]: Stacked cycle values (cycles x frames x components)
        and the attributes of each cycle dataset.
    """
    count = 0
    list_of_arrays = []
    list_of_attrs = []
    for groupPath, set_obj in mekTools.iter_sets(data_group):
        # print (f"Checking set in : {groupPath}")
        if label in groupPath and "Cycle" in groupPath:
            # print(f"Set de {label} detected in : {groupPath}")
            setDetect = data_group.retrieve_set(data_group.name()+groupPath)
            name= setDetect.name()
            values = setDetect.read()
            list_of_arrays.append(values)
            attrs = {}
            for attrIt in setDetect.list_attributes_name():
                attrs[attrIt] = setDetect.retrieve_attribute(attrIt).read()
            list_of_attrs.append(attrs)

            count+=1
  
            


    # if is_list_of_arrays(list_of_arrays):
    #     flat = [x for sublist in list_of_arrays for x in sublist]
    # else:
    #      flat = list_of_arrays

    array_3d = np.stack(list_of_arrays, axis=0)

    return array_3d,list_of_attrs



def gatherCyclesByTrial(conditionGroup, family, label):
    """Gather the normalised cycles of a label, keeping trial name and cycle index.

    Walks ``Normalize/{family}/{trial}/{label}/Cycle{i}`` of a condition group.

    Args:
        conditionGroup: moveck condition group (the one holding ``Normalize``).
        family (str): Path under ``Normalize`` (e.g. ``"Kinematics/Angles"``).
        label (str): Label of the variable (e.g. ``"LKneeAngles"``).

    Returns:
        List[Tuple[str, int, np.ndarray, dict]]: ``(trialName, cycleIndex, values, attrs)``
        sorted by trial name then cycle index. ``values`` is (101, n). 0-d numeric
        attributes are converted to Python ``int``/``float``. Empty if the family
        or the label is missing in every trial.
    """
    familyPath = "Normalize/" + family.strip("/")
    if not conditionGroup.exists_group(familyPath):
        return []
    familyGroup = conditionGroup.retrieve_group(familyPath)

    out = []
    for trialName in sorted(familyGroup.list_group_children_name()):
        trialGroup = familyGroup.retrieve_group(trialName)
        if not trialGroup.exists_group(label):
            continue
        labelGroup = trialGroup.retrieve_group(label)
        cycles = []
        for setName in labelGroup.list_set_children_name():
            if not setName.startswith("Cycle"):
                continue
            try:
                index = int(setName[len("Cycle"):])
            except ValueError:
                continue
            cycles.append((index, setName))
        for index, setName in sorted(cycles):
            setObj = labelGroup.retrieve_set(setName)
            attrs = {}
            for attrName in setObj.list_attributes_name():
                value = setObj.retrieve_attribute(attrName).read()
                if isinstance(value, np.ndarray) and value.ndim == 0:
                    value = value.item()
                attrs[attrName] = value
            out.append((trialName, index, setObj.read(), attrs))
    return out
