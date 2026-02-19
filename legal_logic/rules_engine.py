"""
Legal Rules Engine Module
Orchestrates all legal analysis rules - extracts facts, code decides
"""

import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from enum import Enum

from ingestion.chunker import Chunk
from .encumbrance_analyzer import EncumbranceAnalyzer, EncumbranceAnalysis
from .chain_validator import ChainValidator, ChainValidationResult

logger = logging.getLogger(__name__)


class RiskLevel(Enum):
    """Overall risk level"""
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    CLEAR = "clear"


class IssueCategory(Enum):
    """Category of legal issues"""
    ENCUMBRANCE = "encumbrance"
    OWNERSHIP = "ownership"
    DOCUMENTATION = "documentation"
    LEGAL_DEFECT = "legal_defect"
    VERIFICATION = "verification"


@dataclass
class LegalIssue:
    """A legal issue identified in due diligence"""
    category: IssueCategory
    severity: RiskLevel
    title: str
    description: str
    source_doc: str
    recommendation: str
    requires_action: bool = True


@dataclass
class DueDiligenceReport:
    """Complete due diligence report"""
    property_key: Optional[str]
    
    # Analysis results
    encumbrance_analysis: Optional[EncumbranceAnalysis]
    chain_validation: Optional[ChainValidationResult]
    
    # Issues and risk
    issues: List[LegalIssue]
    overall_risk: RiskLevel
    
    # Summary
    executive_summary: str
    recommendations: List[str]
    
    # Verification requirements
    requires_legal_opinion: bool
    requires_physical_verification: bool
    requires_additional_documents: bool
    additional_docs_needed: List[str] = field(default_factory=list)


class LegalRulesEngine:
    """
    Rules engine for legal analysis
    
    Key principle: Model extracts facts, code decides outcomes
    
    This ensures:
    - Consistent rule application
    - Auditable decisions
    - Defensible conclusions
    """
    
    def __init__(self):
        self.encumbrance_analyzer = EncumbranceAnalyzer()
        self.chain_validator = ChainValidator()
        
        # Rule thresholds
        self.rules = {
            "max_active_mortgages_for_clear": 0,
            "max_chain_breaks_for_medium_risk": 1,
            "min_transfers_for_complex": 5,
            "ec_gap_years_warning": 1,  # Warn if EC gap > 1 year
        }
    
    def analyze_property(self, 
                        chunks: List[Chunk],
                        property_key: Optional[str] = None) -> DueDiligenceReport:
        """
        Run complete due diligence analysis on property documents
        
        Args:
            chunks: All document chunks for the property
            property_key: Optional property identifier
            
        Returns:
            DueDiligenceReport with complete analysis
        """
        logger.info(f"Running due diligence analysis on {len(chunks)} chunks")
        
        issues: List[LegalIssue] = []
        recommendations: List[str] = []
        additional_docs: List[str] = []
        
        # Run encumbrance analysis
        encumbrance_analysis = self.encumbrance_analyzer.analyze(chunks)
        
        # Run chain validation
        chain_validation = self.chain_validator.validate_chain(chunks)
        
        # Apply rules and identify issues
        
        # Rule 1: Active mortgages are critical issues
        if encumbrance_analysis.has_active_mortgage:
            for mortgage in encumbrance_analysis.active_mortgages:
                issues.append(LegalIssue(
                    category=IssueCategory.ENCUMBRANCE,
                    severity=RiskLevel.CRITICAL,
                    title="Active Mortgage Without Release",
                    description=f"Mortgage Doc {mortgage.doc_no} dated {mortgage.date} "
                               f"to {mortgage.mortgagee} has no release on record",
                    source_doc=mortgage.doc_no,
                    recommendation="Obtain release deed from mortgagee before proceeding",
                    requires_action=True
                ))
                additional_docs.append(f"Release deed for mortgage {mortgage.doc_no}")
        
        # Rule 2: Unclear mortgages need verification
        for mortgage in encumbrance_analysis.unclear_mortgages:
            issues.append(LegalIssue(
                category=IssueCategory.ENCUMBRANCE,
                severity=RiskLevel.MEDIUM,
                title="Mortgage Status Unclear",
                description=f"Mortgage Doc {mortgage.doc_no} - status could not be determined. "
                           f"Notes: {', '.join(mortgage.notes)}",
                source_doc=mortgage.doc_no,
                recommendation="Verify mortgage status with original mortgagee",
                requires_action=True
            ))
        
        # Rule 3: Chain breaks are high severity
        if chain_validation.breaks:
            for brk in chain_validation.breaks:
                issues.append(LegalIssue(
                    category=IssueCategory.OWNERSHIP,
                    severity=RiskLevel.HIGH,
                    title="Ownership Chain Break",
                    description=f"Missing link between {brk['expected_seller']} "
                               f"and {brk['actual_seller']} at Doc {brk['doc_no']}",
                    source_doc=brk["doc_no"],
                    recommendation="Obtain linking document to establish chain",
                    requires_action=True
                ))
                additional_docs.append(f"Document linking {brk['expected_seller']} to {brk['actual_seller']}")
        
        # Rule 4: Litigation/attachment is critical
        for enc in encumbrance_analysis.other_encumbrances:
            if enc["type"] in ["attachment", "lis_pendens"]:
                issues.append(LegalIssue(
                    category=IssueCategory.LEGAL_DEFECT,
                    severity=RiskLevel.CRITICAL,
                    title="Court Attachment/Lis Pendens",
                    description=f"{enc['type'].replace('_', ' ').title()} recorded "
                               f"in Doc {enc['doc_no']}",
                    source_doc=enc["doc_no"],
                    recommendation="Do not proceed without court clearance",
                    requires_action=True
                ))
        
        # Rule 5: No EC entries might indicate issues
        ec_chunks = [c for c in chunks if c.chunk_type == "ec_entry"]
        if not ec_chunks:
            issues.append(LegalIssue(
                category=IssueCategory.DOCUMENTATION,
                severity=RiskLevel.MEDIUM,
                title="No EC Entries Found",
                description="Encumbrance Certificate appears to have no entries",
                source_doc="EC",
                recommendation="Verify if EC period covers full ownership period",
                requires_action=False
            ))
        
        # Calculate overall risk
        overall_risk = self._calculate_overall_risk(issues, encumbrance_analysis, chain_validation)
        
        # Generate recommendations
        recommendations = self._generate_recommendations(issues, overall_risk)
        
        # Generate executive summary
        executive_summary = self._generate_executive_summary(
            encumbrance_analysis, chain_validation, issues, overall_risk
        )
        
        return DueDiligenceReport(
            property_key=property_key,
            encumbrance_analysis=encumbrance_analysis,
            chain_validation=chain_validation,
            issues=issues,
            overall_risk=overall_risk,
            executive_summary=executive_summary,
            recommendations=recommendations,
            requires_legal_opinion=overall_risk in [RiskLevel.CRITICAL, RiskLevel.HIGH],
            requires_physical_verification=True,  # Always recommended
            requires_additional_documents=len(additional_docs) > 0,
            additional_docs_needed=additional_docs
        )
    
    def _calculate_overall_risk(self,
                                issues: List[LegalIssue],
                                encumbrance: EncumbranceAnalysis,
                                chain: ChainValidationResult) -> RiskLevel:
        """Calculate overall risk level based on rules"""
        
        # Critical issues = Critical risk
        critical_issues = [i for i in issues if i.severity == RiskLevel.CRITICAL]
        if critical_issues:
            return RiskLevel.CRITICAL
        
        # Active mortgages = High risk
        if encumbrance.has_active_mortgage:
            return RiskLevel.HIGH
        
        # Multiple chain breaks = High risk
        if len(chain.breaks) > self.rules["max_chain_breaks_for_medium_risk"]:
            return RiskLevel.HIGH
        
        # Any high severity issues = High risk
        high_issues = [i for i in issues if i.severity == RiskLevel.HIGH]
        if high_issues:
            return RiskLevel.HIGH
        
        # Unclear mortgages or single chain break = Medium risk
        if encumbrance.unclear_mortgages or chain.breaks:
            return RiskLevel.MEDIUM
        
        # Medium severity issues = Medium risk
        medium_issues = [i for i in issues if i.severity == RiskLevel.MEDIUM]
        if medium_issues:
            return RiskLevel.MEDIUM
        
        # Low severity issues only = Low risk
        low_issues = [i for i in issues if i.severity == RiskLevel.LOW]
        if low_issues:
            return RiskLevel.LOW
        
        # No issues = Clear
        return RiskLevel.CLEAR
    
    def _generate_recommendations(self,
                                  issues: List[LegalIssue],
                                  overall_risk: RiskLevel) -> List[str]:
        """Generate recommendations based on issues and risk"""
        recommendations = []
        
        if overall_risk == RiskLevel.CRITICAL:
            recommendations.append("DO NOT PROCEED with transaction until critical issues are resolved")
            recommendations.append("Engage a legal expert for detailed title examination")
        
        if overall_risk == RiskLevel.HIGH:
            recommendations.append("Proceed with caution - significant issues need resolution")
            recommendations.append("Obtain legal opinion before advancing payment")
        
        # Add issue-specific recommendations (deduplicated)
        seen_recs = set()
        for issue in issues:
            if issue.recommendation and issue.recommendation not in seen_recs:
                recommendations.append(issue.recommendation)
                seen_recs.add(issue.recommendation)
        
        # Standard recommendations based on risk
        if overall_risk != RiskLevel.CLEAR:
            recommendations.append("Verify property boundaries through physical inspection")
            recommendations.append("Check for any pending cases in local courts")
        
        if overall_risk == RiskLevel.CLEAR:
            recommendations.append("Title appears clear based on available documents")
            recommendations.append("Recommend standard verification before transaction")
        
        return recommendations
    
    def _generate_executive_summary(self,
                                    encumbrance: EncumbranceAnalysis,
                                    chain: ChainValidationResult,
                                    issues: List[LegalIssue],
                                    overall_risk: RiskLevel) -> str:
        """Generate executive summary of due diligence"""
        
        summary_parts = []
        
        # Risk statement
        risk_statements = {
            RiskLevel.CRITICAL: "CRITICAL RISK - Transaction NOT recommended until issues are resolved.",
            RiskLevel.HIGH: "HIGH RISK - Significant concerns require attention before proceeding.",
            RiskLevel.MEDIUM: "MEDIUM RISK - Some issues identified that need verification.",
            RiskLevel.LOW: "LOW RISK - Minor concerns noted but manageable.",
            RiskLevel.CLEAR: "CLEAR - No significant issues found in available documents."
        }
        summary_parts.append(risk_statements[overall_risk])
        
        # Encumbrance summary
        if encumbrance.has_active_mortgage:
            summary_parts.append(
                f"Active Mortgages: {len(encumbrance.active_mortgages)} mortgage(s) "
                "found without release on record."
            )
        elif encumbrance.mortgages:
            summary_parts.append(
                f"Mortgages: {len(encumbrance.mortgages)} mortgage(s) found, "
                f"all appear released/cancelled."
            )
        else:
            summary_parts.append("No mortgage entries found in documents.")
        
        # Chain summary
        if chain.is_valid:
            summary_parts.append(
                f"Ownership Chain: Complete chain established from "
                f"{chain.original_owner or 'original owner'} to "
                f"{chain.current_owner or 'current owner'}."
            )
        else:
            summary_parts.append(
                f"Ownership Chain: {len(chain.breaks)} break(s) identified in "
                f"chain of {len(chain.transfers)} transfers."
            )
        
        # Issue count
        if issues:
            by_severity = {}
            for issue in issues:
                sev = issue.severity.value
                by_severity[sev] = by_severity.get(sev, 0) + 1
            
            issue_summary = ", ".join([f"{count} {sev}" for sev, count in by_severity.items()])
            summary_parts.append(f"Issues Found: {len(issues)} total ({issue_summary}).")
        else:
            summary_parts.append("No issues identified in analysis.")
        
        return " ".join(summary_parts)
    
    def validate_for_transaction(self, 
                                 report: DueDiligenceReport) -> Dict[str, Any]:
        """
        Final validation check for transaction readiness
        
        Returns:
            Dict with clear_to_proceed, blockers, and action_items
        """
        blockers = []
        action_items = []
        
        # Check for critical blockers
        for issue in report.issues:
            if issue.severity == RiskLevel.CRITICAL:
                blockers.append(issue.title)
            elif issue.requires_action:
                action_items.append(f"{issue.title}: {issue.recommendation}")
        
        # Additional checks
        if report.encumbrance_analysis and report.encumbrance_analysis.has_active_mortgage:
            blockers.append("Active mortgage(s) require release before transaction")
        
        if report.chain_validation and not report.chain_validation.is_valid:
            if len(report.chain_validation.breaks) > 1:
                blockers.append("Multiple breaks in ownership chain")
            else:
                action_items.append("Single chain break needs linking document")
        
        clear_to_proceed = len(blockers) == 0 and report.overall_risk in [
            RiskLevel.CLEAR, RiskLevel.LOW
        ]
        
        return {
            "clear_to_proceed": clear_to_proceed,
            "risk_level": report.overall_risk.value,
            "blockers": blockers,
            "action_items": action_items,
            "requires_legal_opinion": report.requires_legal_opinion,
            "documents_needed": report.additional_docs_needed
        }
    
    def format_full_report(self, report: DueDiligenceReport) -> str:
        """Format complete due diligence report"""
        lines = [
            "=" * 70,
            "LAND DUE DILIGENCE REPORT",
            "=" * 70,
            "",
            f"Property: {report.property_key or 'Not specified'}",
            f"Overall Risk: {report.overall_risk.value.upper()}",
            "",
            "EXECUTIVE SUMMARY",
            "-" * 50,
            report.executive_summary,
            "",
        ]
        
        # Issues section
        if report.issues:
            lines.append("ISSUES IDENTIFIED")
            lines.append("-" * 50)
            for i, issue in enumerate(report.issues, 1):
                lines.append(f"{i}. [{issue.severity.value.upper()}] {issue.title}")
                lines.append(f"   {issue.description}")
                lines.append(f"   → {issue.recommendation}")
                lines.append("")
        
        # Encumbrance analysis
        if report.encumbrance_analysis:
            lines.append(self.encumbrance_analyzer.format_report(report.encumbrance_analysis))
        
        # Chain validation
        if report.chain_validation:
            lines.append(self.chain_validator.format_report(report.chain_validation))
        
        # Recommendations
        lines.append("FINAL RECOMMENDATIONS")
        lines.append("-" * 50)
        for i, rec in enumerate(report.recommendations, 1):
            lines.append(f"{i}. {rec}")
        
        lines.append("")
        lines.append("=" * 70)
        lines.append("END OF REPORT")
        lines.append("=" * 70)
        
        return "\n".join(lines)
