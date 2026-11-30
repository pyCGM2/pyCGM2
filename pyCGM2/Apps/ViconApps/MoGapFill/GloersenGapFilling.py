"""Vicon Nexus operation: Gloersen PCA-based gap filling."""
import argparse
from pyCGM2.Gap import gapFillingProcedures
from pyCGM2.Gap import gapFilters

import pyCGM2
LOGGER = pyCGM2.LOGGER


def main(args=None):
    """Run the application: fill marker gaps with the Gloersen PCA-based method from the trial loaded in Vicon Nexus.

    Args:
        args (argparse.Namespace, optional): Parsed command-line arguments. If None, arguments are
            parsed from the command line.
    """
    if args  is None:
        parser = argparse.ArgumentParser(description='Gloersen PCA-based Gap filling')
        parser.add_argument('--markers', nargs='*', help='list of markers',required=False)
        args = parser.parse_args()


    try:
        from viconnexusapi import ViconNexus
        from pyCGM2.Nexus import nexusFilters
        from pyCGM2.Nexus import nexusUtils
        from pyCGM2.Nexus import nexusTools
        NEXUS = ViconNexus.ViconNexus()
        NEXUS_PYTHON_CONNECTED = NEXUS.Client.IsConnected()
    except:
        LOGGER.logger.error("Vicon nexus not connected")
        NEXUS_PYTHON_CONNECTED = False

    if NEXUS_PYTHON_CONNECTED:  # run Operation

        DATA_PATH, filenameLabelledNoExt = nexusTools.getTrialName(NEXUS)

        LOGGER.logger.info("data Path: " + DATA_PATH)
        LOGGER.logger.info("file: " + filenameLabelledNoExt)

        # checkActivatedSubject(NEXUS,subjects)
        subject = nexusTools.getActiveSubject(NEXUS)
        LOGGER.logger.info("Gap filling for subject %s" % (subject))

        # btkAcq builder
        nacf = nexusFilters.NexusConstructAcquisitionFilter(NEXUS,
            DATA_PATH, filenameLabelledNoExt, subject, analogChannels=[])
        acq = nacf.build()

        #acq = btkTools.smartReader(str(DATA_PATH+filenameLabelledNoExt+".c3d"))

        gfp = gapFillingProcedures.Gloersen2016GapFillingProcedure()
        gff = gapFilters.GapFillingFilter(gfp, acq)
        markers = args.markers if args.markers else None
        gff.fill(markers= markers)



        filledAcq = gff.getFilledAcq()
        filledMarkers = gff.getFilledMarkers()

        for marker in filledMarkers:
            nexusTools.setTrajectoryFromAcq(NEXUS, subject, marker, filledAcq)
    else:
        return 0

if __name__ == "__main__":

    main(args=None)
